"""Extract fixed DAD-PDD features from an autoregressive language model."""

from dataclasses import dataclass
from typing import Literal

import torch
from torch import Tensor, nn


@dataclass(frozen=True)
class DADFeatures:
    token_features: Tensor  # [batch, tokens, vocabulary]
    lexical_matches: Tensor  # [batch, tokens], bool
    attention_mask: Tensor  # [batch, tokens], bool, True for real tokens


def _token_mask(target_ids: Tensor, attention_mask: Tensor | None) -> Tensor:
    if target_ids.ndim != 2 or not all(target_ids.shape) or target_ids.dtype != torch.long:
        raise ValueError("target_ids must be a non-empty [batch, tokens] LongTensor")
    if attention_mask is None:
        return torch.ones_like(target_ids, dtype=torch.bool)
    if attention_mask.shape != target_ids.shape:
        raise ValueError("attention_mask must have the same shape as target_ids")
    return attention_mask.to(device=target_ids.device, dtype=torch.bool)


def _scored_ranks(logits: Tensor, threshold: int) -> Tensor:
    # Equal logits retain their vocabulary order, matching argmax's tie break.
    sorted_ids = torch.argsort(logits, dim=-1, descending=True, stable=True)
    order = torch.arange(1, logits.size(-1) + 1, device=logits.device)
    ranks = torch.empty_like(sorted_ids).scatter_(-1, sorted_ids, order.expand_as(sorted_ids))
    # Equation (4) gives the score of rank 1 to every rank at or below K.
    ranks.masked_fill_(ranks <= threshold, 1)
    return -ranks.float().sigmoid()


@torch.no_grad()
def features_from_logits(
    next_token_logits: Tensor,
    target_ids: Tensor,
    *,
    activation_threshold: int,
    attention_mask: Tensor | None = None,
    token_representation: Literal["scored_rank", "probability"] = "scored_rank",
) -> DADFeatures:
    """Build features from logits aligned with each target token, including the first."""
    mask = _token_mask(target_ids, attention_mask).to(next_token_logits.device)
    if (
        next_token_logits.ndim != 3
        or next_token_logits.shape[:2] != target_ids.shape
        or next_token_logits.size(-1) == 0
        or not next_token_logits.is_floating_point()
    ):
        raise ValueError("next_token_logits must be floating-point [batch, tokens, vocabulary]")
    target_ids = target_ids.to(next_token_logits.device).masked_fill(~mask, 0)
    if ((target_ids < 0) | (target_ids >= next_token_logits.size(-1))).any():
        raise ValueError("Unmasked target token IDs must be within the output vocabulary")

    if token_representation == "scored_rank":
        if not isinstance(activation_threshold, int) or activation_threshold < 1:
            raise ValueError("activation_threshold must be a positive integer")
        token_features = _scored_ranks(next_token_logits, activation_threshold)
    elif token_representation == "probability":
        token_features = torch.softmax(next_token_logits, dim=-1, dtype=torch.float32)
    else:
        raise ValueError(f"Unknown token representation: {token_representation}")

    lexical_matches = next_token_logits.argmax(dim=-1).eq(target_ids) & mask
    token_features.masked_fill_(~mask.unsqueeze(-1), 0)
    return DADFeatures(token_features, lexical_matches, mask)


@torch.no_grad()
def extract_features(
    target_model: nn.Module,
    target_ids: Tensor,
    *,
    bos_token_id: int,
    activation_threshold: int,
    attention_mask: Tensor | None = None,
    token_representation: Literal["scored_rank", "probability"] = "scored_rank",
    vocab_size: int | None = None,
) -> DADFeatures:
    """Query an eval-mode causal LM for p(token | target prefix) at every position.

    Supply target IDs without a prepended BOS and right-pad with attention_mask
    when batching. The optional vocab_size excludes trailing unused logit columns.
    """
    if target_model.training:
        raise ValueError("Set target_model.eval() before extracting features")
    mask = _token_mask(target_ids, attention_mask)
    if not mask[:, 0].all() or ((~mask[:, :-1]) & mask[:, 1:]).any():
        raise ValueError("Every target must contain at least one token and use right padding")

    # Position t of this input ends in the last token of the true prefix x_<t.
    bos = target_ids.new_full((target_ids.size(0), 1), bos_token_id)
    prefix_tokens = target_ids[:, :-1].masked_fill(~mask[:, :-1], bos_token_id)
    prefix_ids = torch.cat((bos, prefix_tokens), dim=1)
    prefix_mask = torch.cat((torch.ones_like(mask[:, :1]), mask[:, :-1]), dim=1)
    logits = target_model(
        input_ids=prefix_ids,
        attention_mask=prefix_mask.long(),
        use_cache=False,
        return_dict=True,
    ).logits
    if vocab_size is not None:
        if not 1 <= vocab_size <= logits.size(-1):
            raise ValueError("vocab_size must be within the model's logit width")
        logits = logits[..., :vocab_size]
    return features_from_logits(
        logits,
        target_ids,
        activation_threshold=activation_threshold,
        attention_mask=mask,
        token_representation=token_representation,
    )
