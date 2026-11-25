"""Tune a linear WikiMIA readout on cached DAD-PDD features."""

import argparse
import hashlib
import itertools
import random
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch
import torch.nn.functional as F

from .classifier import DADPDDClassifier
from .wikimia import bert_vectors, center_rank_inputs, roc_auc, save_json, stratify


def stratified_folds(labels, count, seed):
    """Return stratified validation folds indexed relative to the development set."""
    rng = random.Random(seed)
    folds = [[] for _ in range(count)]
    for label in (0, 1):
        ids = [i for i, value in enumerate(labels) if value == label]
        if count < 2 or len(ids) < count:
            raise ValueError("Each class must have at least one example per fold")
        rng.shuffle(ids)
        for fold, indices in enumerate(folds):
            indices.extend(ids[fold::count])
    return [sorted(ids) for ids in folds]


def pooled_features(rows, indices, vocab):
    rank = torch.zeros(len(indices), vocab)
    match = torch.zeros(len(indices), 4)
    for j, i in enumerate(indices):
        pos, token, score, lexical = rows[i]
        # The prefix for the first prediction is always BOS. Exclude that distribution.
        keep = pos > 0
        rank[j].index_add_(0, token[keep].long(), 1 + score[keep])
        hits = lexical[1:].float()
        if hits.numel():
            match[j, 0] = hits.mean()
            match[j, 1] = hits[hits.numel() // 2:].mean()
            for width in (2, 3):
                if hits.numel() >= width:
                    match[j, width] = hits.unfold(0, width, 1).prod(1).mean()
    # Square-root frequencies keep common vocabulary items from dominating similarity.
    rank.div_(rank.sum(1, keepdim=True).clamp_min(1e-12)).sqrt_()
    return {"rank": rank, "match": match}


def configurations():
    for blocks in (("bert",), ("rank", "match"), ("bert", "rank", "match")):
        for penalty in (0.1, 1.0):
            yield dict(blocks=blocks, solver="ridge", penalty=penalty)
        for lr, beta2, decay in itertools.product((0.01, 0.03), (0.95, 0.999), (0.01, 0.1)):
            yield dict(blocks=blocks, solver="adamw", lr=lr, beta2=beta2, weight_decay=decay)


def fold_kernels(grams, fit, validation):
    """Center and scale each block with fit rows only (unit average squared norm)."""
    blocks = {}
    for name, gram in grams.items():
        train = gram[fit][:, fit]
        cross = gram[validation][:, fit]
        average = train.mean(0)
        centered = train - average - average[:, None] + average.mean()
        scale = centered.diagonal().mean().clamp_min(1e-12)
        cross = cross - cross.mean(1, keepdim=True) - average + average.mean()
        blocks[name] = (centered / scale, cross / scale, scale)
    return blocks


def fit_head(kernel, labels, config):
    """Fit a kernel ridge or a full-batch logistic readout in the training span."""
    if config["solver"] == "ridge":
        targets = labels * 2 - 1
        bias = targets.mean()
        system = kernel.clone()
        system.diagonal().add_(config["penalty"])
        return torch.linalg.solve(system, targets - bias), bias
    weights = torch.zeros_like(labels, requires_grad=True)
    bias = torch.zeros((), dtype=labels.dtype, requires_grad=True)
    optimizer = torch.optim.AdamW(
        [{"params": [weights]}, {"params": [bias], "weight_decay": 0.0}],
        lr=config["lr"], betas=(0.9, config["beta2"]), weight_decay=config["weight_decay"],
    )
    for _ in range(60):
        optimizer.zero_grad(set_to_none=True)
        F.binary_cross_entropy_with_logits(kernel @ weights + bias, labels).backward()
        optimizer.step()
    return weights.detach(), bias.detach()


def combined(blocks, names, index):
    return sum(blocks[name][index] for name in names) / len(names)


def select(grams, labels, fold_ids, configs):
    scores = [[] for _ in configs]
    for validation in fold_ids:
        held = set(validation)
        fit = [i for i in range(len(labels)) if i not in held]
        blocks = fold_kernels(grams, fit, validation)
        for config, values in zip(configs, scores):
            names = config["blocks"]
            weights, bias = fit_head(combined(blocks, names, 0), labels[fit], config)
            logits = combined(blocks, names, 1) @ weights + bias
            values.append(roc_auc(labels[validation], logits))
    history = [dict(config=c, fold_auc=values, mean_auc=float(np.mean(values)))
               for c, values in zip(configs, scores)]
    return max(history, key=lambda record: record["mean_auc"]), history


def refit(features, grams, labels, config):
    """Collapse the dual readout into one deployable linear weight per feature block."""
    blocks = fold_kernels(grams, list(range(len(labels))), [])
    names = config["blocks"]
    alpha, bias = fit_head(combined(blocks, names, 0), labels, config)
    weights = {}
    for name in names:
        x = features[name].double()
        mean = x.mean(0)
        weights[name] = (x - mean).T @ alpha / (len(names) * blocks[name][2])
        bias = bias - mean @ weights[name]
    return dict(weights=weights, bias=bias)


def score(head, features):
    return head["bias"] + sum(features[k].double() @ w for k, w in head["weights"].items())


def make_encoder(vocab, length, seed, device):
    torch.manual_seed(seed)
    model = DADPDDClassifier(vocab, length)
    center_rank_inputs(model, 0.005)
    return model.eval().to(device)


def predict_cached(checkpoint, rows, indices, *, device="cpu", batch_size=2, encoder=None):
    """Score compatible cache rows with a loaded readout.pt and its fixed encoder seed."""
    names = checkpoint["config"]["blocks"]
    vocab = checkpoint["metadata"]["vocab_size"]
    query = pooled_features(rows, indices, vocab) if "rank" in names else {}
    if "bert" in names:
        if encoder is None:
            encoder = make_encoder(vocab, checkpoint["max_length"], checkpoint["encoder_seed"], device)
        query["bert"] = bert_vectors(encoder, rows, indices, vocab, batch_size)
    return score(checkpoint["head"], query)


def experiment(folder, data, output, args):
    if output.resolve() == folder.resolve():
        raise ValueError("Use a separate output directory to preserve the source run")
    pack = torch.load(folder / "features.pt", map_location="cpu", weights_only=True)
    rows, meta = pack["rows"], pack["metadata"]
    vocab, length = meta["vocab_size"], meta["length"]
    parquet, = data.glob(f"WikiMIA_length{length}-*.parquet")
    if hashlib.sha256(parquet.read_bytes()).hexdigest() != meta["data_sha256"]:
        raise ValueError("Parquet file differs from feature cache")
    labels = pq.read_table(parquet, columns=["label"]).column("label").to_pylist()
    if len(rows) != len(labels) or set(labels) != {0, 1}:
        raise ValueError("Expected one cached row per labeled binary example")
    train, test = stratify(range(len(rows)), labels, 0.30, args.split_seed)
    y = torch.tensor([labels[i] for i in train], dtype=torch.float64)
    folds = [ids for seed in args.fold_seeds for ids in stratified_folds(y.tolist(), 3, seed)]

    # Sequence capacity is a property of the original cache, shared with the baseline.
    capacity = max(row[3].numel() for row in rows)
    model = make_encoder(vocab, capacity, args.encoder_seed, args.device)
    dev = pooled_features(rows, train, vocab)
    dev["bert"] = bert_vectors(model, rows, train, vocab, args.batch_size)
    grams = {}
    for name, features in dev.items():
        x = features.double()
        grams[name] = x @ x.T
    best, history = select(grams, y, folds, list(configurations()))
    config = best["config"]
    head = refit(dev, grams, y, config)
    del dev, grams
    # Only the chosen configuration is evaluated on the outer holdout.
    artifact = dict(head=head, config=config, metadata=meta, max_length=capacity,
                    encoder_seed=args.encoder_seed)
    logits = predict_cached(artifact, rows, test, batch_size=args.batch_size, encoder=model).tolist()
    held_labels = [labels[i] for i in test]
    output.mkdir(parents=True, exist_ok=True)
    checkpoint = output / "readout.pt"
    temporary = checkpoint.with_suffix(".pt.tmp")
    torch.save(artifact, temporary)
    temporary.replace(checkpoint)
    save_json(output / "result.json", dict(
        meta, split_seed=args.split_seed, encoder_seed=args.encoder_seed,
        fold_seeds=args.fold_seeds, validation_folds=[[train[i] for i in ids] for ids in folds],
        batch_size=args.batch_size, device=args.device, train_ids=train, test_ids=test,
        validation_history=history, selected=best, test_logits=logits, test_labels=held_labels,
        test_auc=roc_auc(held_labels, logits),
    ))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True, help="Root containing model/length/features.pt")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--data", type=Path, default=Path("tmp/datasets/WikiMIA/data"))
    parser.add_argument("--models", nargs="+", default=["opt", "neo", "llama", "pythia"])
    parser.add_argument("--lengths", type=int, nargs="+", default=[32, 64, 128])
    parser.add_argument("--split-seed", type=int, default=42)
    parser.add_argument("--fold-seeds", type=int, nargs="+", default=[43, 97])
    parser.add_argument("--encoder-seed", type=int, default=42)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cpu")
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--cuda-allocator-gib", type=float, default=3.0,
                        help="Maximum memory reserved by this process's PyTorch CUDA allocator")
    args = parser.parse_args()
    if args.batch_size < 1 or len(set(args.fold_seeds)) != len(args.fold_seeds):
        parser.error("Use a positive batch size and distinct fold seeds")
    if args.device == "cuda":
        total = torch.cuda.get_device_properties(0).total_memory
        if not 0 < args.cuda_allocator_gib <= total / 2**30:
            parser.error("The CUDA allocator budget must fit the device")
        torch.cuda.set_per_process_memory_fraction(args.cuda_allocator_gib * 2**30 / total)
    torch.set_num_threads(min(6, torch.get_num_threads()))
    for model, length in itertools.product(args.models, args.lengths):
        group = Path(model) / str(length)
        print(f"Running {group}", flush=True)
        experiment(args.cache / group, args.data, args.output / group, args)


if __name__ == "__main__":
    main()
