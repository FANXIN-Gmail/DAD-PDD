import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch
from torch import nn
from torch.nn.functional import binary_cross_entropy, one_hot
from transformers import (
    GPTNeoConfig,
    GPTNeoForCausalLM,
    GPTNeoXConfig,
    GPTNeoXForCausalLM,
    LlamaConfig,
    LlamaForCausalLM,
    OPTConfig,
    OPTForCausalLM,
)

from dad_pdd import DADFeatures, DADPDDClassifier, extract_features, features_from_logits


class ToyCausalLM(nn.Module):
    """A predictable next-token model with the same forward interface as a causal LM."""

    def __init__(self):
        super().__init__()
        self.bias = nn.Parameter(torch.arange(5, dtype=torch.float32))

    def forward(self, *, input_ids, attention_mask, use_cache, return_dict):
        self.last_inputs = input_ids
        self.last_mask = attention_mask
        self.used_cache = use_cache
        self.returned_dict = return_dict
        return SimpleNamespace(logits=one_hot((input_ids + 1) % 5, 5) * 10 + self.bias)


class DADPDDTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(5)

    def test_equation_4_keeps_vocabulary_order_and_breaks_ties(self):
        logits = torch.tensor([[[0.1, 0.8, 0.3, 0.8, -1.0], [0.5, 0.3, 0.2, 0.1, 0.4]]])
        features = features_from_logits(logits, torch.tensor([[1, 4]]), activation_threshold=2)
        scored_ranks = torch.tensor([[[4, 1, 3, 1, 5], [1, 3, 4, 5, 1]]], dtype=torch.float32)
        torch.testing.assert_close(features.token_features, -scored_ranks.sigmoid())
        self.assertEqual(features.lexical_matches.tolist(), [[True, False]])

        unclipped = features_from_logits(logits, torch.tensor([[1, 4]]), activation_threshold=1)
        true_ranks = torch.tensor([[[4, 1, 3, 2, 5], [1, 3, 4, 5, 2]]], dtype=torch.float32)
        torch.testing.assert_close(unclipped.token_features, -true_ranks.sigmoid())

    def test_probability_ablation_ignores_padded_positions(self):
        logits = torch.tensor([[[0.0, 1.0], [10.0, -10.0]]], requires_grad=True)
        features = features_from_logits(
            logits,
            torch.tensor([[1, -100]]),
            activation_threshold=1,
            attention_mask=torch.tensor([[1, 0]]),
            token_representation="probability",
        )
        torch.testing.assert_close(features.token_features[0, 0], logits[0, 0].softmax(dim=-1))
        torch.testing.assert_close(features.token_features[0, 1], torch.zeros(2))
        self.assertEqual(features.lexical_matches.tolist(), [[True, False]])
        self.assertFalse(features.token_features.requires_grad)

    def test_causal_alignment_uses_the_true_prefix_and_bos(self):
        target = ToyCausalLM().eval()
        ids = torch.tensor([[1, 4, 0, 2], [3, 4, -100, -100]])
        mask = torch.tensor([[1, 1, 1, 1], [1, 1, 0, 0]])
        features = extract_features(
            target, ids, bos_token_id=0, activation_threshold=2, attention_mask=mask
        )
        self.assertEqual(target.last_inputs.tolist(), [[0, 1, 4, 0], [0, 3, 4, 0]])
        self.assertEqual(target.last_mask.tolist(), [[1, 1, 1, 1], [1, 1, 1, 0]])
        self.assertEqual(
            features.lexical_matches.tolist(), [[True, False, True, False], [False, True, False, False]]
        )
        self.assertEqual(features.attention_mask.tolist(), mask.bool().tolist())
        self.assertEqual(features.token_features.shape, (2, 4, 5))
        self.assertFalse(target.used_cache)
        self.assertTrue(target.returned_dict)
        self.assertFalse(features.token_features.requires_grad)

    def test_extraction_rejects_non_right_padding(self):
        with self.assertRaisesRegex(ValueError, "right padding"):
            extract_features(
                ToyCausalLM().eval(),
                torch.tensor([[1, 2, 3]]),
                bos_token_id=0,
                activation_threshold=1,
                attention_mask=torch.tensor([[1, 0, 1]]),
            )

    def test_tiny_models_from_the_four_target_families(self):
        common = dict(
            vocab_size=24, max_position_embeddings=32, hidden_size=16,
            bos_token_id=1, eos_token_id=2, pad_token_id=0,
        )
        one_layer = dict(num_hidden_layers=1, num_attention_heads=2)
        models = (
            (GPTNeoForCausalLM, GPTNeoConfig(
                **common, num_layers=1, num_heads=2, attention_types=[[["global"], 1]],
            )),
            (OPTForCausalLM, OPTConfig(
                **common, **one_layer, ffn_dim=32, word_embed_proj_dim=16,
            )),
            (LlamaForCausalLM, LlamaConfig(
                **common, **one_layer, intermediate_size=32, num_key_value_heads=2,
            )),
            (GPTNeoXForCausalLM, GPTNeoXConfig(
                **common, **one_layer, intermediate_size=32,
            )),
        )
        ids = torch.tensor([[3, 4, 5, 6], [7, 8, -100, -100]])
        mask = torch.tensor([[1, 1, 1, 1], [1, 1, 0, 0]])
        classifier = DADPDDClassifier(22, 4, hidden_size=8, num_heads=2, num_layers=1).eval()
        for model_class, config in models:
            with self.subTest(model=model_class.__name__), torch.no_grad():
                target = model_class(config).eval()
                features = extract_features(
                    target, ids, bos_token_id=1, activation_threshold=3,
                    attention_mask=mask, vocab_size=22,
                )
                reference = target(input_ids=torch.tensor([[1, 7]]), use_cache=False).logits
                single = features_from_logits(
                    reference[..., :22], ids[1:2, :2], activation_threshold=3
                )
                self.assertEqual(features.token_features.shape, (2, 4, 22))
                torch.testing.assert_close(features.token_features[1, :2], single.token_features[0])
                torch.testing.assert_close(features.lexical_matches[1, :2], single.lexical_matches[0])
                self.assertTrue(classifier(features).probabilities.isfinite().all())

    def test_classifier_padding_does_not_change_the_prediction(self):
        target = ToyCausalLM().eval()
        classifier = DADPDDClassifier(5, 4, hidden_size=8, num_heads=2, num_layers=1).eval()
        short = extract_features(target, torch.tensor([[1, 3]]), bos_token_id=0, activation_threshold=1)
        padded = extract_features(
            target,
            torch.tensor([[1, 3, -100, -100]]),
            bos_token_id=0,
            activation_threshold=1,
            attention_mask=torch.tensor([[1, 1, 0, 0]]),
        )
        torch.testing.assert_close(classifier(short).logits, classifier(padded).logits)
        self.assertIsNone(classifier(short).loss)

    def test_lexical_ablation_drops_matching_signal(self):
        logits = torch.tensor([[[0.1, 0.4, 0.8], [0.5, 0.9, 0.3]]])
        features = features_from_logits(logits, torch.tensor([[2, 0]]), activation_threshold=1)
        flipped = DADFeatures(features.token_features, ~features.lexical_matches, features.attention_mask)
        for enabled in (True, False):
            with self.subTest(use_lexical_matching=enabled):
                classifier = DADPDDClassifier(
                    3, 2, hidden_size=8, num_heads=2, num_layers=1, use_lexical_matching=enabled
                ).eval()
                bert = classifier.bert_classifier
                with torch.no_grad(), patch.object(bert, "forward", wraps=bert.forward) as forward:
                    classifier(features)
                    original = forward.call_args.kwargs["inputs_embeds"]
                    classifier(flipped)
                    modified = forward.call_args.kwargs["inputs_embeds"]
                torch.testing.assert_close(original[:, 0], modified[:, 0], rtol=0, atol=0)
                self.assertEqual(torch.allclose(original[:, 1:], modified[:, 1:]), not enabled)

    def test_end_to_end_loss_and_backward_without_parameter_updates(self):
        target = ToyCausalLM().eval()
        features = extract_features(
            target, torch.tensor([[1, 3, 0], [2, 4, 0]]), bos_token_id=0, activation_threshold=2
        )
        classifier = DADPDDClassifier(5, 3, hidden_size=8, num_heads=2, num_layers=1, dropout=0.0)
        before = {name: value.detach().clone() for name, value in classifier.named_parameters()}
        labels = torch.tensor([0.0, 1.0])
        output = classifier(features, labels)

        self.assertEqual(output.logits.shape, (2,))
        torch.testing.assert_close(output.probabilities, output.logits.sigmoid())
        torch.testing.assert_close(output.loss, binary_cross_entropy(output.probabilities, labels))
        output.loss.backward()
        for name, value in classifier.named_parameters():
            with self.subTest(parameter=name):
                self.assertIsNotNone(value.grad)
                self.assertTrue(value.grad.isfinite().all())
                torch.testing.assert_close(value, before[name], rtol=0, atol=0)
        matching_grad = classifier.matching_embedding.weight.grad
        self.assertEqual(matching_grad.shape, (2, 5))
        self.assertTrue(matching_grad.abs().sum(dim=1).gt(0).all())
        self.assertIsNone(target.bias.grad)


if __name__ == "__main__":
    unittest.main()
