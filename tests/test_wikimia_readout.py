import unittest

import torch

from dad_pdd.wikimia_readout import (
    combined, fit_head, fold_kernels, pooled_features, refit, score, stratified_folds,
)


class ReadoutTests(unittest.TestCase):
    def test_folds_cover_each_class_once_per_repeat(self):
        labels = [0] * 11 + [1] * 8
        folds = stratified_folds(labels, 3, 43)
        self.assertEqual(sorted(i for fold in folds for i in fold), list(range(len(labels))))
        for label in (0, 1):
            counts = [sum(labels[i] == label for i in fold) for fold in folds]
            self.assertLessEqual(max(counts) - min(counts), 1)
        self.assertEqual(folds, stratified_folds(labels, 3, 43))
        self.assertNotEqual(folds, stratified_folds(labels, 3, 97))

    def test_pooling_uses_rank_mass_and_contiguous_matches_after_bos(self):
        row = (torch.tensor([0, 1, 2, 3]), torch.tensor([3, 2, 2, 0]),
               torch.tensor([-0.75, -0.75, -0.75, -0.5]), torch.tensor([False, True, True, False]))
        first_only = tuple(v[:1] for v in row)
        views = pooled_features([row, first_only], [1, 0], 4)
        torch.testing.assert_close(views["rank"][1], torch.tensor([0.5, 0, 0.5, 0]).sqrt())
        torch.testing.assert_close(views["match"][1], torch.tensor([2 / 3, 0.5, 0.5, 0]))
        for view in views.values():
            self.assertTrue(view[0].eq(0).all())

    def test_primal_weights_reproduce_holdout_kernel_scores(self):
        rng = torch.Generator().manual_seed(7)
        xs = {k: torch.randn(9, d, generator=rng).double() + 10 for k, d in (("bert", 8), ("rank", 4))}
        train, held = list(range(6)), [6, 7, 8]
        y = torch.tensor([1, 0, 1, 0, 1, 0], dtype=torch.double)
        dev = {k: x[train] for k, x in xs.items()}
        train_grams = {k: x @ x.T for k, x in dev.items()}
        grams = {k: x @ x.T for k, x in xs.items()}
        blocks = fold_kernels(grams, train, held)
        for solver in ("ridge", "adamw"):
            config = dict(solver=solver, blocks=["rank", "bert"], penalty=0.1,
                          lr=0.01, beta2=0.95, weight_decay=0.01)
            head = refit(dev, train_grams, y, config)
            weights, bias = fit_head(combined(blocks, config["blocks"], 0), y, config)
            expected = combined(blocks, config["blocks"], 1) @ weights + bias
            torch.testing.assert_close(score(head, {k: x[held] for k, x in xs.items()}), expected)
            # Query normalization is independent of other evaluation examples.
            single = fold_kernels(grams, train, held[:1])
            torch.testing.assert_close(combined(single, config["blocks"], 1),
                                       combined(blocks, config["blocks"], 1)[:1])
