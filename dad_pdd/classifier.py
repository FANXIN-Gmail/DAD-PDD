"""Randomly initialized BERT sequence classifier for DAD-PDD."""

from dataclasses import dataclass

import torch
from torch import Tensor, nn
from torch.nn.functional import binary_cross_entropy_with_logits
from transformers import BertConfig, BertForSequenceClassification

from .features import DADFeatures


@dataclass(frozen=True)
class DADPDDOutput:
    logits: Tensor
    probabilities: Tensor
    loss: Tensor | None


class _FusedBertEmbeddings(nn.Module):
    """Keep BERT's input normalization and dropout for the fused DAD-PDD embeddings."""

    def __init__(self, normalization: nn.LayerNorm, dropout: nn.Dropout) -> None:
        super().__init__()
        self.normalization = normalization
        self.dropout = dropout

    def forward(self, *, inputs_embeds: Tensor, **_unused: object) -> Tensor:
        return self.dropout(self.normalization(inputs_embeds))


class DADPDDClassifier(nn.Module):
    """Sum the three input embeddings and classify the encoded CLS token."""

    def __init__(
        self,
        vocab_size: int,
        max_length: int,
        *,
        hidden_size: int = 768,
        num_heads: int = 12,
        num_layers: int = 12,
        dropout: float = 0.1,
        use_lexical_matching: bool = True,
    ) -> None:
        super().__init__()
        if min(vocab_size, max_length, hidden_size, num_heads, num_layers) < 1:
            raise ValueError("Vocabulary, sequence and encoder dimensions must be positive")
        if hidden_size % num_heads != 0:
            raise ValueError("hidden_size must be divisible by num_heads")

        config = BertConfig(
            vocab_size=1,  # Placeholder for the word embedding replaced below.
            max_position_embeddings=max_length + 1,
            hidden_size=hidden_size,
            num_attention_heads=num_heads,
            num_hidden_layers=num_layers,
            intermediate_size=4 * hidden_size,
            hidden_dropout_prob=dropout,
            attention_probs_dropout_prob=dropout,
            num_labels=1,
        )
        self.bert_classifier = BertForSequenceClassification(config)
        embeddings = self.bert_classifier.bert.embeddings
        self.bert_classifier.bert.embeddings = _FusedBertEmbeddings(
            embeddings.LayerNorm, embeddings.dropout
        )

        self.position_embedding = nn.Parameter(torch.empty(max_length, vocab_size))
        self.rank_cls = nn.Parameter(torch.empty(vocab_size))
        nn.init.normal_(self.position_embedding, std=config.initializer_range)
        nn.init.normal_(self.rank_cls, std=config.initializer_range)
        self.matching_embedding = None
        if use_lexical_matching:
            self.matching_embedding = nn.Embedding(2, vocab_size)
            self.matching_cls = nn.Parameter(torch.empty(vocab_size))
            nn.init.normal_(self.matching_embedding.weight, std=config.initializer_range)
            nn.init.normal_(self.matching_cls, std=config.initializer_range)

        self.input_projection = nn.Linear(vocab_size, hidden_size, bias=False)

    def forward(self, features: DADFeatures, labels: Tensor | None = None) -> DADPDDOutput:
        token_features = features.token_features
        max_length, vocab_size = self.position_embedding.shape
        if token_features.ndim != 3 or token_features.size(-1) != vocab_size:
            raise ValueError("token_features must be [batch, tokens, classifier vocabulary]")
        batch_size, length, _ = token_features.shape
        if not batch_size or not 1 <= length <= max_length:
            raise ValueError("Input must be non-empty and fit the classifier's max_length")
        if features.attention_mask.shape != (batch_size, length):
            raise ValueError("attention_mask must align with the token features")

        inputs = token_features.to(self.position_embedding.dtype) + self.position_embedding[:length]
        cls = self.rank_cls
        if self.matching_embedding is not None:
            if features.lexical_matches.shape != (batch_size, length):
                raise ValueError("lexical_matches must align with the token features")
            inputs = inputs + self.matching_embedding(features.lexical_matches.long())
            cls = cls + self.matching_cls

        # CLS has its own embedding and no positional embedding.
        sequence = torch.cat((cls.expand(batch_size, 1, -1), inputs), dim=1)
        valid_tokens = torch.cat(
            (torch.ones_like(features.attention_mask[:, :1]), features.attention_mask), dim=1
        )
        output = self.bert_classifier(
            inputs_embeds=self.input_projection(sequence),
            attention_mask=valid_tokens,
            return_dict=True,
        )
        logits = output.logits.squeeze(-1)
        loss = None
        if labels is not None:
            if labels.shape != logits.shape:
                raise ValueError("labels must contain one value per sequence")
            loss = binary_cross_entropy_with_logits(logits, labels.to(logits))
        return DADPDDOutput(logits, logits.sigmoid(), loss)
