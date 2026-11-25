"""Run the stratified K=1 MIMIR experiment. Run again to resume completed folds."""

import argparse
import gc
import subprocess
import sys
from pathlib import Path
from statistics import mean

import numpy as np
import torch
from filelock import FileLock

from .mimir_data import DOMAINS, MODELS, fingerprint, lock_json, read, register, sha256
from .mimir_features import atomic_torch, feature_rows, model_path
from .mimir_recipes import PackedRanks, build, fit_model, recipes
from .wikimia import predict, roc_auc, save_json


def rank_auc(labels, scores):
    y = np.asarray(labels)
    _, inverse, counts = np.unique(scores, return_counts=True, return_inverse=True)
    ranks = (np.cumsum(counts) - (counts - 1) / 2)[inverse]
    pos = y.sum()
    return float((ranks[y == 1].sum() - pos * (pos + 1) / 2) / (pos * (len(y) - pos)))


def verified_result(folder, identity, draw):
    rec = read(folder / "result.json")
    expected_y = [int(key.startswith("train/")) for key in draw["test"]]
    if (rec["identity"] != identity or rec["test_ids"] != draw["test"]
            or rec["development_ids"] != draw["development"] or rec["test_labels"] != expected_y
            or len(rec["logits"]) != len(expected_y)
            or not np.isfinite(rec["logits"]).all()
            or rec["auc"] != rank_auc(expected_y, rec["logits"])
            or rec["checkpoint_sha256"] != sha256(folder / "classifier.pt")):
        raise ValueError(f"Failed result verification: {folder}")
    return rec


def tune(folder, identity, draw, data, candidates):
    keys, rows, labels, packed, vocab, context = data
    indices = {key: i for i, key in enumerate(keys)}
    scores = []
    for name, cfg in candidates.items():
        fold_scores = {epoch: [] for epoch in cfg["stops"]}
        for f, valid_keys in enumerate(draw["folds"]):
            fit_keys = sorted(set(draw["development"]) - set(valid_keys))
            metadata = dict(identity=identity, recipe=name, fit=fit_keys, validation=valid_keys)
            path = folder / f"{name}-fold-{f + 1}.json"
            if not path.exists():
                print(folder, name, f"fold {f + 1}/3", flush=True)
                net, history, gradients = fit_model(
                    rows, labels, packed, [indices[k] for k in fit_keys], [indices[k] for k in valid_keys],
                    vocab, context, cfg, max(cfg["stops"]), 2 if name == "native_pos15" else 8)
                del net
                save_json(path, dict(metadata=metadata, history=history, gradient_norms=gradients))
            cached = read(path)
            if cached["metadata"] != metadata or [r["epoch"] for r in cached["history"]] != cfg["stops"]:
                raise ValueError(f"Incompatible fold: {path}")
            for r in cached["history"]:
                y = [labels[indices[k]] for k in valid_keys]
                if r["auc"] != rank_auc(y, r["logits"]):
                    raise ValueError(f"Fold AUC mismatch: {path}")
                fold_scores[r["epoch"]].append(r["auc"])
        scores.extend(dict(recipe=name, epoch=e, folds=values, mean_auc=mean(values))
                      for e, values in fold_scores.items())
    chosen = max(scores, key=lambda row: (row["mean_auc"], -row["epoch"]))
    lock_json(folder / "selection.json", dict(identity=identity, candidates=scores, selected=chosen))
    return chosen


def run_draw(folder, identity, draw, keys, rows, vocab, context, candidates):
    folder.mkdir(parents=True, exist_ok=True)
    labels = [int(key.startswith("train/")) for key in keys]
    packed = PackedRanks(rows)
    chosen = tune(folder, identity, draw, (keys, rows, labels, packed, vocab, context), candidates)
    ids = {key: i for i, key in enumerate(keys)}
    train = [ids[k] for k in draw["development"]]
    test = [ids[k] for k in draw["test"]]
    y = [labels[i] for i in test]
    cfg = candidates[chosen["recipe"]]
    print(folder, "refitting", chosen["recipe"], "epoch", chosen["epoch"], flush=True)
    net, _, gradients = fit_model(rows, labels, packed, train, [], vocab, context, cfg,
                                  chosen["epoch"], 2 if chosen["recipe"] == "native_pos15" else 8)
    del packed
    scores = predict(net, rows, test, vocab, 2)
    checkpoint = folder / "classifier.pt"
    atomic_torch(checkpoint, dict(identity=identity, config=cfg, epoch=chosen["epoch"], context=context,
                                  vocab_size=vocab, state_dict=net.state_dict()))
    del net
    state = torch.load(checkpoint, map_location="cpu", weights_only=True, mmap=True)
    replay = build(vocab, context, cfg)
    replay.load_state_dict(state["state_dict"])
    del state
    replay_scores = predict(replay, rows, test, vocab, 2)
    np.testing.assert_allclose(replay_scores, scores, rtol=1e-5, atol=1e-5)
    auc = roc_auc(y, scores)
    if rank_auc(y, replay_scores) != auc:
        raise ValueError(f"Replayed AUC mismatch: {folder}")
    save_json(folder / "result.json", dict(identity=identity, selected=chosen, auc=auc,
              checkpoint_sha256=sha256(checkpoint), development_ids=draw["development"],
              test_ids=draw["test"], test_labels=y, logits=scores, gradient_norms=gradients,
              replay_max_error=float(np.max(np.abs(np.array(replay_scores) - scores)))))
    print(folder, "verified test AUC", auc, flush=True)


def report(out, manifest, run_id):
    sizes = ("160m", "1.4b", "2.8b", "6.9b", "12b")
    rows = {}
    total = 0
    for domain, info in manifest["domains"].items():
        for size in sizes:
            results = []
            for i, draw in enumerate(info["draws"], 1):
                folder = out / size / domain / f"draw-{i}"
                if (folder / "result.json").is_file():
                    r = read(folder / "result.json")
                    if r["identity"] != [run_id, size, domain, i]:
                        raise ValueError(f"Foreign result under {folder}")
                    results.append(dict(draw=i, auc=r["auc"], recipe=r["selected"]["recipe"],
                                        epoch=r["selected"]["epoch"]))
            if results:
                winner = max(results, key=lambda r: r["auc"])
                first = next((r for r in results if r["draw"] == 1), None)
                rows[f"{size}/{domain}"] = dict(first=first, best=winner, completed=len(results),
                                                gain=winner["auc"] - first["auc"] if first else None)
                total += len(results)
    ndraws = len(manifest["domains"][DOMAINS[0]]["draws"])
    summary = dict(identity=run_id, context=manifest["context"], completed=total,
                   expected=len(sizes)*len(DOMAINS)*ndraws, groups=rows)
    document = ["# MIMIR 实验结果", "", f"全局上下文 {manifest['context']} token。已复核 {total}/{summary['expected']} 份测试结果。"]
    for field, title in (("first", "首套固定样本的测试 AUC"), ("best", "跨抽样与划分的探索最高 AUC")):
        document.extend(["", "## " + title, "", "| 类别 | " + " | ".join(sizes) + " |", "|---|" + "---:|"*len(sizes)])
        averages = {s: [] for s in sizes}
        for domain in DOMAINS:
            cells = []
            for size in sizes:
                group = rows.get(f"{size}/{domain}", {})
                rec = group.get(field)
                if not rec:
                    cells.append("—")
                    continue
                cell = f"{rec['auc']:.4f}"
                if field == "best":
                    gain = group["gain"]
                    change = f"{gain:+.4f}" if gain is not None else "待首套"
                    cell += f"（套 {rec['draw']}，{rec['recipe']}，第 {rec['epoch']} 轮，{change}）"
                cells.append(cell)
                if field == "first" or group["completed"] == ndraws:
                    averages[size].append(rec["auc"])
            document.append("| " + " | ".join([domain, *cells]) + " |")
        means = [mean(averages[s]) if len(averages[s]) == len(DOMAINS) else None for s in sizes]
        document.append("| 七类宏平均 | " + " | ".join("—" if v is None else f"{v:.4f}" for v in means) + " |")
        summary[field + "_macro"] = mean(means) if all(v is not None for v in means) else None
        if summary[field + "_macro"] is not None:
            document.extend(["", f"35 组等权宏平均 {mean(means):.4f}。"])
    save_json(out / "summary.json", summary)
    tmp = out / "report.md.tmp"
    tmp.write_text("\n".join(document) + "\n", encoding="utf-8")
    tmp.replace(out / "report.md")


def execute(args):
    manifest, tokens = register(args.data, args.weights, args.output, args.sample_count, args.seeds,
                                recipes(), args.context)
    run_id = fingerprint(manifest)
    report(args.output, manifest, run_id)
    if args.register_only:
        return
    if not torch.cuda.is_available():
        raise RuntimeError("Pythia extraction and training require CUDA")
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("highest")
    for model in args.models:
        for domain in args.domains:
            info = manifest["domains"][domain]
            folder = args.output / model / domain
            if args.stage == "features":
                requested = [d for i, d in enumerate(info["draws"], 1) if not args.draws or i in args.draws]
                keys = sorted({k for d in requested for k in d["development"] + d["test"]})
                feature_rows(model_path(args.weights, model), model, manifest["tokenizer_sha256"], info,
                             tokens[domain], keys, folder / "features", args.context)
                continue
            for i, draw in enumerate(info["draws"], 1):
                if args.draws and i not in args.draws:
                    continue
                dest = folder / f"draw-{i}"
                identity = [run_id, model, domain, i]
                if (dest / "result.json").is_file():
                    verified_result(dest, identity, draw)
                    continue
                keys = sorted(draw["development"] + draw["test"])
                rows, vocab = feature_rows(model_path(args.weights, model), model, manifest["tokenizer_sha256"],
                                           info, tokens[domain], keys, folder / "features", args.context)
                run_draw(dest, identity, draw, keys, rows, vocab, args.context, manifest["recipes"])
                verified_result(dest, identity, draw)
                report(args.output, manifest, run_id)
                del rows
                gc.collect()
                torch.cuda.empty_cache()


def queue(args):
    """Release the target-model process before any detector allocates optimizer state."""
    common = [sys.executable, "-X", "faulthandler", "-u", "-m", "dad_pdd.mimir",
              "--output", str(args.output), "--data", str(args.data), "--weights", str(args.weights),
              "--context", str(args.context), "--sample-count", str(args.sample_count),
              "--seeds", *map(str, args.seeds)]
    subprocess.run([*common, "--register-only"], check=True)
    for model in args.models:
        for domain in args.domains:
            requested = args.draws or list(range(1, len(args.seeds) + 1))
            batches = [requested]
            if model == "6.9b" and domain == DOMAINS[0] and 1 in requested:
                batches = [[1], [n for n in requested if n != 1]]
            for batch in filter(None, batches):
                folder = args.output / model / domain
                missing = [n for n in batch if not (folder / f"draw-{n}" / "result.json").exists()]
                group = ["--models", model, "--domains", domain, "--draws"]
                if missing:
                    subprocess.run([*common, *group, *map(str, missing), "--stage", "features"], check=True)
                subprocess.run([*common, *group, *map(str, batch), "--stage", "train"], check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("tmp/datasets/MIMIR"))
    parser.add_argument("--weights", type=Path, default=Path("tmp/weights"))
    parser.add_argument("--output", type=Path)
    parser.add_argument("--context", type=int, choices=(256, 512), default=512)
    parser.add_argument("--sample-count", type=int, default=500)
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 97, 173, 271])
    parser.add_argument("--models", nargs="+", choices=MODELS, default=list(MODELS))
    parser.add_argument("--domains", nargs="+", choices=DOMAINS, default=list(DOMAINS))
    parser.add_argument("--draws", nargs="+", type=int)
    parser.add_argument("--register-only", action="store_true")
    parser.add_argument("--stage", choices=("features", "train"), help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.draws and any(i < 1 or i > len(args.seeds) for i in args.draws):
        parser.error("Draw index lies outside the registered seed list")
    if args.output is None:
        args.output = Path("tmp/runs") / f"mimir-{args.context}"
    args.output.mkdir(exist_ok=True, parents=True)
    if args.stage or args.register_only:
        with FileLock(str(args.output / "runner.lock"), timeout=0):
            execute(args)
    else:
        with FileLock(str(args.output / "queue.lock"), timeout=0):
            queue(args)


if __name__ == "__main__":
    main()
