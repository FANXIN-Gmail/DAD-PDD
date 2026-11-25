"""Train and evaluate DAD-PDD on the original WikiMIA length splits."""

import argparse
import gc
import hashlib
import json
import random
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from . import DADFeatures, DADPDDClassifier, extract_features


def save_json(path, value):
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf-8")
    temporary.replace(path)


def stratify(ids, labels, fraction, seed):
    rng = random.Random(seed)
    kept, held_out = [], []
    for label in (0, 1):
        group = [i for i in ids if labels[i] == label]
        rng.shuffle(group)
        cut = round(len(group) * fraction)
        if not 0 < cut < len(group):
            raise ValueError("Each partition must contain examples of both labels")
        kept.extend(group[:cut])
        held_out.extend(group[cut:])
    return sorted(kept), sorted(held_out)


def roc_auc(labels, scores):
    labels, scores = np.asarray(labels), np.asarray(scores)
    if not np.isfinite(scores).all() or set(labels.tolist()) != {0, 1}:
        raise ValueError("AUC requires finite scores and examples from both classes")
    pos, neg = scores[labels == 1, None], scores[labels == 0]
    return float((np.sum(pos > neg) + 0.5 * np.sum(pos == neg)) / (pos.size * neg.size))


def feature_cache(target, tokenizer, texts, k, batch_size):
    bos = tokenizer.bos_token_id
    if bos is None:
        bos = tokenizer.eos_token_id
    if bos is None:
        raise ValueError("Target tokenizer must define a BOS or EOS token")
    tokenized = tokenizer(texts, add_special_tokens=False)["input_ids"]
    rows = [None] * len(texts)
    ordered = sorted(range(len(texts)), key=lambda i: len(tokenized[i]))
    for start in range(0, len(ordered), batch_size):
        group = ordered[start:start + batch_size]
        width = max(len(tokenized[i]) for i in group)
        ids = torch.full((len(group), width), bos, dtype=torch.long)
        mask = torch.zeros_like(ids, dtype=torch.bool)
        for j, i in enumerate(group):
            n = len(tokenized[i])
            ids[j, :n] = torch.tensor(tokenized[i])
            mask[j, :n] = True
        features = extract_features(target, ids.cuda(), attention_mask=mask.cuda(),
                                    bos_token_id=bos, activation_threshold=k, vocab_size=len(tokenizer))
        for j, i in enumerate(group):
            n = len(tokenized[i])
            dense = features.token_features[j, :n]
            # Equation (4) rounds to exactly -1 in float32 for sufficiently low ranks.
            # Store every exception, with its original value, without truncating ranks.
            position, token = torch.where(dense != -1)
            rows[i] = (position.int().cpu(), token.int().cpu(), dense[position, token].cpu(),
                       features.lexical_matches[j, :n].cpu())
        del features, dense
    return rows


def make_batch(rows, indices, vocab, device="cuda"):
    length = max(rows[i][3].numel() for i in indices)
    shape = (len(indices), length)
    values = torch.full((*shape, vocab), -1.0, device=device)
    matches = torch.zeros(shape, dtype=torch.bool, device=device)
    mask = torch.zeros_like(matches)
    for j, i in enumerate(indices):
        positions, tokens, scores, lexical = rows[i]
        n = lexical.numel()
        values[j, positions.to(device=device, dtype=torch.long),
               tokens.to(device=device, dtype=torch.long)] = scores.to(device)
        values[j, n:] = 0
        matches[j, :n] = lexical.to(device)
        mask[j, :n] = True
    return DADFeatures(values, matches, mask)


@torch.no_grad()
def predict(model, rows, indices, vocab, batch_size):
    model.eval()
    scores = []
    for start in range(0, len(indices), batch_size):
        batch = make_batch(rows, indices[start:start + batch_size], vocab, model.rank_cls.device)
        scores.extend(model(batch).logits.cpu().tolist())
    return scores


@torch.no_grad()
def bert_vectors(model, rows, indices, vocab, batch_size):
    """Collect one eval-mode BERT pooler output per example, in input order."""
    head = model.bert_classifier.classifier
    vectors = []

    def collect(_module, inputs):
        vectors.append(inputs[0].detach().double().cpu())

    handle = head.register_forward_pre_hook(collect)
    try:
        predict(model, rows, indices, vocab, batch_size)
    finally:
        handle.remove()
    return torch.cat(vectors)


@torch.no_grad()
def fit_readout(model, rows, labels, train_ids, vocab, batch_size):
    """Fit the final linear layer on the training partition's BERT pooler outputs."""
    head = model.bert_classifier.classifier
    x = bert_vectors(model, rows, train_ids, vocab, batch_size)
    y = torch.tensor([2 * labels[i] - 1 for i in train_ids], dtype=x.dtype)
    mean = x.mean(0)
    centered = x - mean
    kernel = centered @ centered.T
    ridge = 0.1 * kernel.diagonal().mean().clamp_min(1e-12)
    kernel.diagonal().add_(ridge)
    weight = centered.T @ torch.linalg.solve(kernel, y - y.mean())
    bias = y.mean() - mean @ weight
    head.weight.copy_(weight.unsqueeze(0))
    head.bias.copy_(bias.reshape(1))
    return torch.nn.functional.softplus(-y * (x @ weight + bias)).mean().item()


@torch.no_grad()
def center_rank_inputs(model, scale):
    # Offset the common rank floor and reduce noise from position and match embeddings.
    model.position_embedding.mul_(scale).add_(1.0)
    model.matching_embedding.weight.mul_(scale)


def fit(rows, labels, train_ids, val_ids, vocab, lr, epochs, initialization, args):
    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)
    model = DADPDDClassifier(vocab, max(row[3].numel() for row in rows)).cuda()
    if initialization in ("rank_centered", "ridge_head"):
        center_rank_inputs(model, 0.005 if initialization == "ridge_head" else 0.05)
    records = []
    parameters = model.parameters()
    if initialization == "ridge_head":
        loss = fit_readout(model, rows, labels, train_ids, vocab, args.batch_size)
        record = {"epoch": 0, "train_loss": loss}
        if val_ids:
            scores = predict(model, rows, val_ids, vocab, args.batch_size)
            record["validation_auc"] = roc_auc([labels[i] for i in val_ids], scores)
        records.append(record)
        print(f"{initialization} lr={lr:g} {record}", flush=True)
        embeddings = [model.position_embedding, model.matching_embedding.weight]
        embedding_ids = {id(p) for p in embeddings}
        parameters = [
            {"params": [p for p in model.parameters() if id(p) not in embedding_ids]},
            {"params": embeddings, "lr": lr * 0.01, "weight_decay": 0.0},
        ]
    optimizer = torch.optim.AdamW(parameters, lr=lr, weight_decay=0.01, fused=True)
    for epoch in range(1, epochs + 1):
        model.train()
        order = list(train_ids)
        rng.shuffle(order)
        losses = []
        for start in range(0, len(order), args.batch_size):
            indices = order[start:start + args.batch_size]
            features = make_batch(rows, indices, vocab)
            target = torch.tensor([labels[i] for i in indices], device="cuda", dtype=torch.float)
            optimizer.zero_grad(set_to_none=True)
            loss = model(features, target).loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
            losses.append(float(loss.detach()) * len(indices))
        record = {"epoch": epoch, "train_loss": sum(losses) / len(order)}
        if val_ids:
            scores = predict(model, rows, val_ids, vocab, args.batch_size)
            record["validation_auc"] = roc_auc([labels[i] for i in val_ids], scores)
        print(f"{initialization} lr={lr:g} {record}", flush=True)
        records.append(record)
    return model, records


def experiment(rows, labels, vocab, destination, metadata, args):
    train_ids, test_ids = stratify(range(len(rows)), labels, 0.30, args.seed)
    fit_ids, val_ids = stratify(train_ids, labels, 0.80, args.seed + 1)
    validation = []
    torch.cuda.reset_peak_memory_stats()
    for initialization in args.initializations:
        rates = [args.ridge_learning_rate] if initialization == "ridge_head" else args.learning_rates
        for lr in rates:
            candidate, history = fit(rows, labels, fit_ids, val_ids, vocab, lr, args.epochs,
                                     initialization, args)
            validation.extend(dict(r, lr=lr, initialization=initialization) for r in history)
            del candidate
    best = max(validation, key=lambda r: r["validation_auc"])
    final, history = fit(rows, labels, train_ids, [], vocab, best["lr"], best["epoch"],
                         best["initialization"], args)
    scores = predict(final, rows, test_ids, vocab, args.batch_size)
    test_labels = [labels[i] for i in test_ids]
    checkpoint = destination / "classifier.pt"
    temporary = checkpoint.with_suffix(".pt.tmp")
    torch.save({"state_dict": final.state_dict(), "vocab_size": vocab,
                "max_length": max(row[3].numel() for row in rows), "metadata": metadata}, temporary)
    temporary.replace(checkpoint)
    result = dict(metadata, seed=args.seed, batch_size=args.batch_size, learning_rates=args.learning_rates,
                  max_epochs=args.epochs, train_ids=train_ids, validation_ids=val_ids, test_ids=test_ids,
                  test_labels=test_labels, test_logits=scores, test_auc=roc_auc(test_labels, scores),
                  validation_history=validation, selected=best, refit_history=history,
                  training_peak_reserved_gib=torch.cuda.max_memory_reserved()/2**30)
    save_json(destination / "result.json", result)
    print("TEST", destination, result["test_auc"], flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, type=Path, help="Local pretrained causal LM directory")
    parser.add_argument("--data", type=Path, default=Path("tmp/datasets/WikiMIA/data"))
    parser.add_argument("--output", required=True, type=Path, help="Run directory for this model and K")
    parser.add_argument("--lengths", type=int, nargs="+", default=[32, 64, 128])
    parser.add_argument("--threshold", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--extraction-batch-size", type=int, help="Defaults to the classifier batch size")
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--learning-rates", type=float, nargs="+", default=[2e-5, 1e-4])
    parser.add_argument("--initializations", nargs="+", choices=["standard", "rank_centered", "ridge_head"],
                        default=["standard", "rank_centered", "ridge_head"])
    parser.add_argument("--ridge-learning-rate", type=float, default=1e-6)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    extract_batch = args.extraction_batch_size if args.extraction_batch_size is not None else args.batch_size
    if min(args.batch_size, extract_batch, args.epochs, args.threshold) < 1:
        parser.error("Batch sizes, epochs and threshold must be positive")
    if not torch.cuda.is_available():
        raise RuntimeError("This training entry point requires CUDA")
    torch.set_float32_matmul_precision("high")
    torch.manual_seed(args.seed)
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    target = None
    prepared = []
    for length in args.lengths:
        file, = args.data.glob(f"WikiMIA_length{length}-*.parquet")
        data = pq.read_table(file, columns=["input", "label"]).to_pydict()
        if len(set(t.strip().casefold() for t in data["input"])) != len(data["input"]):
            raise ValueError("Duplicate texts require grouped splitting")
        subdir = args.output / str(length)
        subdir.mkdir(parents=True, exist_ok=True)
        metadata = dict(model=str(args.model), threshold=args.threshold, length=length,
                        data_sha256=hashlib.sha256(file.read_bytes()).hexdigest(), vocab_size=len(tokenizer))
        revision = args.model / "revision.txt"
        if revision.exists():
            metadata["model_revision"] = revision.read_text().strip()
        cache = subdir / "features.pt"
        if not cache.exists():
            torch.cuda.reset_peak_memory_stats()
            if target is None:
                target = AutoModelForCausalLM.from_pretrained(
                    args.model, dtype=torch.float16, local_files_only=True
                ).eval().cuda()
            rows = feature_cache(target, tokenizer, data["input"], args.threshold, extract_batch)
            temporary = cache.with_suffix(".pt.tmp")
            torch.save({"metadata": metadata, "rows": rows}, temporary)
            temporary.replace(cache)
            peak = torch.cuda.max_memory_reserved() / 2**30
            save_json(subdir / "extraction.json", {"rows": len(rows), "peak_reserved_gib": peak,
                      "peak_allocated_gib": torch.cuda.max_memory_allocated() / 2**30, "batch_size": extract_batch})
            print(f"Extracted {length}: {len(rows)} rows, peak reserved {peak:.2f} GiB", flush=True)
            del rows
        prepared.append((subdir, metadata, data["label"]))
    del target
    gc.collect()
    torch.cuda.empty_cache()
    for subdir, metadata, labels in prepared:
        pack = torch.load(subdir / "features.pt", weights_only=True)
        if pack["metadata"] != metadata:
            raise ValueError(f"Feature cache settings differ in {subdir}; use a new output directory")
        experiment(pack["rows"], labels, len(tokenizer), subdir, metadata, args)


if __name__ == "__main__":
    main()
