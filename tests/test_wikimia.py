import unittest
from types import SimpleNamespace

import torch
from torch import nn

from dad_pdd import extract_features
from dad_pdd.wikimia import feature_cache, make_batch, roc_auc, stratify


class WikiMIATests(unittest.TestCase):
    def test_stratified_holdout_and_tied_scores(self):
        labels = [0] * 40 + [1] * 60
        train, test = stratify(range(len(labels)), labels, 0.3, 42)
        fit, validation = stratify(train, labels, 0.8, 43)
        self.assertEqual(sum(labels[i] for i in train), 18)
        self.assertEqual(sorted(train + test), list(range(len(labels))))
        self.assertEqual(sorted(fit + validation), train)
        self.assertEqual(roc_auc([1, 0, 0, 1], [0.4, 0.4, 0.1, 0.9]), 0.875)

    @unittest.skipUnless(torch.cuda.is_available(), "The feature cache runs on CUDA")
    def test_cached_rank_features_round_trip_with_padding(self):
        class Tokenizer:
            bos_token_id = 1

            def __len__(self):
                return 32

            def __call__(self, texts, *, add_special_tokens):
                return {"input_ids": [[int(t) for t in text.split()] for text in texts]}

        class Target(nn.Module):
            def forward(self, *, input_ids, **kwargs):
                ids = torch.arange(32, device=input_ids.device)
                return SimpleNamespace(logits=-(input_ids.unsqueeze(-1) - ids).abs().float())

        target = Target().eval().cuda()
        texts = ["1 7 7", "2", "3 4"]
        rows = feature_cache(target, Tokenizer(), texts, 1, 2)
        restored = make_batch(rows, [1, 0], 32)
        ids = torch.tensor([[2, 1, 1], [1, 7, 7]], device="cuda")
        mask = torch.tensor([[1, 0, 0], [1, 1, 1]], device="cuda", dtype=torch.bool)
        direct = extract_features(target, ids, attention_mask=mask, bos_token_id=1, activation_threshold=1)
        for name in ("token_features", "attention_mask", "lexical_matches"):
            torch.testing.assert_close(getattr(restored, name), getattr(direct, name), rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()
