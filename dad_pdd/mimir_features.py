"""Exact K=1 features for Pythia, with bounded device storage and resumable shards."""

import gc

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from .mimir_data import MODELS, sha256


def atomic_torch(path, value):
    temp = path.with_suffix(".pt.tmp")
    torch.save(value, temp)
    temp.replace(path)


def exact_row(logits, ids):
    """Save every non-floor score, breaking ties by ascending vocabulary ID."""
    if not torch.isfinite(logits).all():
        raise ValueError("Nonfinite target logits")
    n, vocab = logits.shape
    # Count all ranks different from the FP32 sigmoid floor on this device.
    ranks = torch.arange(1, min(vocab, 64) + 1, dtype=torch.float32, device=logits.device)
    values = -torch.sigmoid(ranks)
    keep = int((values != -1).sum())
    probe = min(vocab, keep + 1)
    top_values, top_ids = logits.topk(probe, dim=-1)
    # topk is unordered among ties. Sort token IDs first, then stably sort scores.
    by_id = top_ids.argsort(dim=-1)
    top_ids = top_ids.gather(1, by_id)
    top_values = top_values.gather(1, by_id)
    order = top_values.argsort(dim=-1, descending=True, stable=True)
    ranked = top_ids.gather(1, order)[:, :keep].contiguous()
    if probe > keep:
        sorted_values = top_values.gather(1, order)
        tied = sorted_values[:, keep - 1] == sorted_values[:, keep]
        if tied.any():
            ranked[tied] = logits[tied].argsort(dim=-1, descending=True, stable=True)[:, :keep]
    matches = ranked[:, 0] == ids
    return (torch.arange(n, dtype=torch.int32).repeat_interleave(keep),
            ranked.flatten().int().cpu(), values[:keep].cpu().repeat(n), matches.cpu())


def model_path(weights, model):
    folder = weights / ("pythia" if model == "6.9b" else "pythia-" + model)
    expected = f"EleutherAI/pythia-{model}@{MODELS[model]}"
    if (folder / "revision.txt").read_text().strip() != expected:
        raise ValueError(f"Unexpected Pythia checkpoint in {folder}")
    return folder


def load_target(folder):
    return AutoModelForCausalLM.from_pretrained(
        folder, dtype=torch.float16, local_files_only=True, device_map={"": 0},
    ).eval()


@torch.inference_mode()
def extract_batch(model, tokenizer, sequences):
    device = model.get_input_embeddings().weight.device
    if device.type == "meta":
        device = torch.device("cuda:0")
    bos = tokenizer.bos_token_id if tokenizer.bos_token_id is not None else tokenizer.eos_token_id
    width = max(map(len, sequences))
    ids = torch.full((len(sequences), width), bos, device=device, dtype=torch.long)
    mask = torch.zeros_like(ids)
    for i, seq in enumerate(sequences):
        ids[i, 1:len(seq)] = torch.tensor(seq[:-1], device=device)
        mask[i, :len(seq)] = 1
    logits = model(input_ids=ids, attention_mask=mask, use_cache=False).logits
    return [exact_row(logits[i, :len(seq), :len(tokenizer)], torch.tensor(seq, device=logits.device))
            for i, seq in enumerate(sequences)]


def feature_rows(folder, model, vocab_hash, domain_info, tokens, keys, cache, context):
    cache.mkdir(exist_ok=True, parents=True)
    if sha256(folder / "tokenizer.json") != vocab_hash:
        raise ValueError(f"Tokenizer does not match registered sample lengths: {folder}")
    tokenizer = AutoTokenizer.from_pretrained(folder, local_files_only=True)
    identity = dict(files=domain_info["files"], revision=MODELS[model], tokenizer=vocab_hash,
                    threshold=1, context=context)
    rows = {}
    wanted = set(keys)
    for shard in sorted(cache.glob("part-*.pt")):
        pack = torch.load(shard, map_location="cpu", weights_only=True)
        if pack["identity"] != identity:
            raise ValueError(f"Incompatible feature cache {shard}")
        rows.update((key, row) for key, row in pack["rows"].items() if key in wanted)
    todo = sorted(wanted - rows.keys(), key=lambda k: (len(tokens[k]), k))
    if todo:
        from .mimir_pythia import LayerwisePythia
        size = sum(p.stat().st_size for p in folder.glob("*.safetensors"))
        free_bytes, _ = torch.cuda.mem_get_info(0)
        stream = model in ("6.9b", "12b") or size + 1200 * 2**20 > free_bytes
        target = LayerwisePythia(folder, free_bytes) if stream else load_target(folder)
        print(model, cache.parent.name, "extracting", len(todo), "texts", flush=True)
        for start in range(0, len(todo), 64):
            part = {}
            chunk = todo[start:start + 64]
            step = len(chunk) if stream else 2
            for i in range(0, len(chunk), step):
                batch = chunk[i:i + step]
                sequences = [tokens[k] for k in batch]
                try:
                    extracted = (target.extract(tokenizer, sequences) if stream else
                                 extract_batch(target, tokenizer, sequences))
                except torch.OutOfMemoryError:
                    if len(batch) == 1:
                        raise
                    extracted = None
                if extracted is None:
                    print("GPU batch did not fit", model, [len(s) for s in sequences], "retrying singly", flush=True)
                    torch.cuda.empty_cache()
                    extracted = [(target.extract(tokenizer, [s])[0] if stream else
                                  extract_batch(target, tokenizer, [s])[0]) for s in sequences]
                part.update(zip(batch, extracted))
            path = cache / f"part-{len(list(cache.glob('part-*.pt'))):04d}.pt"
            atomic_torch(path, dict(identity=identity, rows=part))
            rows.update(part)
            print("cached", start + len(chunk), "/", len(todo), flush=True)
        del target
        gc.collect()
        torch.cuda.empty_cache()
    return [rows[k] for k in keys], len(tokenizer)
