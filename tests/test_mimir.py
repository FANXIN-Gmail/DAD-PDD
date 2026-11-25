import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch

from dad_pdd.features import features_from_logits
from dad_pdd.mimir import rank_auc, report
from dad_pdd.mimir_data import DOMAINS, VARIANT, corpus, draws, lock_json, read
from dad_pdd.mimir_features import exact_row, extract_batch
from dad_pdd.mimir_recipes import PackedRanks, build, recipes
from dad_pdd.wikimia import make_batch, roc_auc


class MimirTests(unittest.TestCase):
    @unittest.skipUnless(torch.cuda.is_available(), "CUDA extraction parity")
    def test_target_cache_preserves_bos_vocab_and_padding_on_cuda(self):
        class Target:
            def get_input_embeddings(self):
                return SimpleNamespace(weight=torch.zeros(1, device="cuda"))

            def __call__(self, input_ids, attention_mask, use_cache):
                self.seen = input_ids.tolist(), attention_mask.tolist()
                vocab = torch.arange(96, device="cuda")
                self.logits = (-((input_ids[:, :, None] - vocab) % 4)).half()
                self.logits[:, :, 88:] = 100
                return SimpleNamespace(logits=self.logits)

        class Tokenizer:
            bos_token_id = 7

            def __len__(self):
                return 88

        target = Target()
        rows = extract_batch(target, Tokenizer(), [[31, 6, 0], [7]])
        self.assertEqual(target.seen, ([[7, 31, 6], [7, 7, 7]], [[1, 1, 1], [1, 0, 0]]))
        direct = features_from_logits(target.logits[:, :, :88], torch.tensor([[31, 6, 0], [7, 0, 0]]),
                                      activation_threshold=1, attention_mask=torch.tensor([[1, 1, 1], [1, 0, 0]]))
        rebuilt = make_batch(rows, [0, 1], 88, "cuda")
        torch.testing.assert_close(direct.token_features, rebuilt.token_features, atol=0, rtol=0)
        torch.testing.assert_close(direct.lexical_matches, rebuilt.lexical_matches)

    def test_exact_rank_cache_handles_ties_and_vocab_sizes(self):
        for vocab in (8, 17, 80):
            logits = torch.randint(0, 3, (5, vocab)).float()
            logits[1] = 1
            ids = torch.tensor([0, 0, 2, 2, 3])
            row = exact_row(logits, ids)
            dense = make_batch([row], [0], vocab, "cpu")
            expected = features_from_logits(logits[None], ids[None], activation_threshold=1)
            torch.testing.assert_close(dense.token_features, expected.token_features, rtol=0, atol=0)
            torch.testing.assert_close(dense.lexical_matches, expected.lexical_matches)

    def test_packed_forward_and_gradients(self):
        torch.manual_seed(1)
        vocab = 80
        rows = [exact_row(torch.randn(n, vocab), torch.randint(0, vocab, (n,))) for n in (7, 3)]
        cfg = dict(recipes()["stable_terms"], hidden_size=12, num_heads=3, num_layers=1, dropout=0.)
        net = build(vocab, 8, cfg, "cpu").eval()
        dense = net(make_batch(rows, [0, 1], vocab, "cpu")).logits
        dense_grads = torch.autograd.grad(dense.sum(), (net.position_embedding, net.input_projection.weight))
        sparse = PackedRanks(rows, "cpu").forward(net, [0, 1])
        sparse_grads = torch.autograd.grad(sparse.sum(), (net.position_embedding, net.input_projection.weight))
        torch.testing.assert_close(dense, sparse, atol=2e-5, rtol=2e-4)
        for a, b in zip(dense_grads, sparse_grads):
            torch.testing.assert_close(a, b, atol=2e-5, rtol=1e-3)

    def test_global_prefix_limit_and_collisions(self):
        tokenizer = SimpleNamespace(encode_batch=lambda texts, **_: [SimpleNamespace(ids=list(map(ord, t))) for t in texts])
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            for folder, texts in (("train", ["abcX", "abcd", "member"]), ("test", ["abcZ", "holdout"])):
                (root / folder).mkdir()
                (root / folder / f"github_{VARIANT}.jsonl").write_text(
                    "\n".join(map(json.dumps, texts)), encoding="utf-8")
            ids, labels, tokens, info = corpus(root, "github", tokenizer, 3)
            self.assertEqual(ids, ["train/2", "test/1"])
            self.assertEqual(labels["test/1"], 0)
            self.assertEqual(tokens["train/2"], list(map(ord, "mem")))
            self.assertEqual(len(info["excluded"]), 3)
            self.assertEqual(len(info["truncated"]), 5)

    def test_registered_splits_and_rank_auc(self):
        labels = {f"{y}/{i}": y for y in (0, 1) for i in range(1000)}
        seeds = [42, 97, 173, 271]
        four = draws(list(labels), labels, "arxiv", 500, seeds)
        self.assertEqual(four, draws(list(labels), labels, "arxiv", 500, seeds))
        self.assertEqual(len({tuple(d["test"]) for d in four}), 4)
        for d in four:
            dev, test = d["development"], d["test"]
            self.assertEqual((len(dev), sum(labels[k] for k in dev)), (150, 75))
            self.assertEqual((len(test), sum(labels[k] for k in test)), (350, 175))
            self.assertTrue(set(dev).isdisjoint(test))
            self.assertEqual(sorted(k for fold in d["folds"] for k in fold), dev)
        self.assertEqual(rank_auc([0, 1, 1, 0], [2., 2., 1., -1.]), roc_auc([0, 1, 1, 0], [2., 2., 1., -1.]))

    def test_resume_and_partial_report(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            manifest = dict(context=512, domains={k: dict(draws=[{}, {}]) for k in DOMAINS})
            lock_json(root / "manifest.json", manifest)
            lock_json(root / "manifest.json", manifest)
            with self.assertRaises(ValueError):
                lock_json(root / "manifest.json", dict(manifest, context=256))
            for i, auc in ((1, .6), (2, .6)):
                dest = root / "6.9b" / "arxiv" / f"draw-{i}"
                dest.mkdir(parents=True)
                lock_json(dest / "result.json", dict(identity=["key", "6.9b", "arxiv", i], auc=auc,
                          selected=dict(recipe="stable_terms", epoch=4)))
            report(root, manifest, "key")
            summary = read(root / "summary.json")
            self.assertEqual(summary["completed"], 2)
            self.assertEqual(summary["groups"]["6.9b/arxiv"]["best"]["draw"], 1)
            self.assertIsNone(summary["best_macro"])


if __name__ == "__main__":
    unittest.main()
