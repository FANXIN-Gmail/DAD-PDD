"""Register stratified MIMIR draws against the original member and nonmember files."""

import hashlib
import json
import random
from tokenizers import Tokenizer

from .wikimia import save_json, stratify
from .wikimia_readout import stratified_folds


DOMAINS = ("wikipedia_(en)", "github", "arxiv", "hackernews", "dm_mathematics",
           "pubmed_central", "pile_cc")
MODELS = {
    "6.9b": "c0e3eee36dc47af0c49f361c74cfe459c09f7f23",
    "160m": "50f5173d932e8e61f858120bcb800b97af589f46",
    "1.4b": "fedc38a16eea3bd36a96b906d78d11d2ce18ed79",
    "2.8b": "2a259cdd96a4beb1cdf467512e3904197345f6a9",
    "12b": "bb1e3e710cdf6b524461d543cfb5ba773f0a81b6",
}
VARIANT = "ngram_13_0.8"


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(2**20), b""):
            digest.update(block)
    return digest.hexdigest()


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def lock_json(path, value):
    if path.exists():
        if read(path) != value:
            raise ValueError(f"Registered settings differ in {path}. Use a fresh output directory.")
    else:
        save_json(path, value)


def derived_seed(seed, domain, purpose):
    return int(fingerprint([seed, domain, purpose])[:16], 16)


def corpus(root, domain, tokenizer, context):
    ids, labels, tokens, dropped, hashes = [], {}, {}, [], {}
    seen = {}
    truncated = []
    for folder, label in (("train", 1), ("test", 0)):
        path = root / folder / f"{domain}_{VARIANT}.jsonl"
        hashes[folder] = sha256(path)
        texts = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
        for line, (text, encoded) in enumerate(zip(texts, tokenizer.encode_batch(texts, add_special_tokens=False))):
            key = f"{folder}/{line}"
            norm = text.strip().casefold()
            if norm in seen:
                raise ValueError(f"Duplicate text in {domain}: {key} and {seen[norm]}")
            seen[norm] = key
            if not encoded.ids:
                dropped.append(dict(id=key, tokens=len(encoded.ids)))
                continue
            if len(encoded.ids) > context:
                truncated.append(key)
            ids.append(key)
            labels[key] = label
            tokens[key] = encoded.ids[:context]
    prefixes = {}
    for key in ids:
        prefixes.setdefault(tuple(tokens[key]), []).append(key)
    omit = set()
    for same in prefixes.values():
        if len(same) > 1:
            duplicates = same if len({labels[k] for k in same}) > 1 else same[1:]
            for key in duplicates:
                omit.add(key)
                dropped.append(dict(id=key, duplicate_prefix=same[0]))
    eligible = [key for key in ids if key not in omit]
    return eligible, labels, tokens, dict(files=hashes, excluded=dropped, truncated=truncated)


def draws(ids, labels, domain, size, seeds):
    if size < 40 or size % 2 or not seeds or len(set(seeds)) != len(seeds):
        raise ValueError("Use an even sample count of at least 40 and distinct draw seeds")
    groups = [[key for key in ids if labels[key] == label] for label in (0, 1)]
    result = []
    for seed in seeds:
        sample_seed = derived_seed(seed, domain, "sample")
        split_seed = derived_seed(seed, domain, "split")
        fold_seed = derived_seed(seed, domain, "fold")
        rng = random.Random(sample_seed)
        sample = sorted(key for group in groups for key in rng.sample(group, size // 2))
        dev, test = stratify(sample, labels, .3, split_seed)
        folds = [[dev[i] for i in fold] for fold in stratified_folds([labels[k] for k in dev], 3, fold_seed)]
        result.append(dict(seed=seed, sample_seed=sample_seed, split_seed=split_seed,
                           fold_seed=fold_seed, development=dev, test=test, folds=folds))
    return result


def register(data, weights, output, size, seeds, recipes, context=512):
    if context not in (256, 512):
        raise ValueError("Choose one common context length of 256 or 512")
    tokenizer_file = weights / "pythia" / "tokenizer.json"
    tokenizer = Tokenizer.from_file(str(tokenizer_file))
    manifest = dict(variant=VARIANT, context=context, threshold=1, sample_count=size,
                    tokenizer_sha256=sha256(tokenizer_file), models=MODELS, recipes=recipes,
                    initialization_seed=42, domains={})
    all_tokens = {}
    for domain in DOMAINS:
        ids, labels, tokens, info = corpus(data / "cache_100_200_1000_512", domain, tokenizer, context)
        info["draws"] = draws(ids, labels, domain, size, seeds)
        manifest["domains"][domain] = info
        all_tokens[domain] = tokens
    output.mkdir(parents=True, exist_ok=True)
    lock_json(output / "manifest.json", manifest)
    return manifest, all_tokens
