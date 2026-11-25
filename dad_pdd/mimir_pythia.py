"""Evaluate the native GPT-NeoX layers on small batches with bounded weight residency."""

from contextlib import contextmanager

import torch
from accelerate import init_empty_weights
from safetensors import safe_open
from transformers import AutoConfig, AutoModelForCausalLM
from transformers.masking_utils import create_causal_mask


class LayerwisePythia:
    def __init__(self, folder, free_bytes):
        cfg = AutoConfig.from_pretrained(folder, local_files_only=True)
        if cfg.model_type != "gpt_neox":
            raise ValueError("The layerwise loader requires a Pythia checkpoint")
        self.files = {}
        for path in sorted(folder.glob("*.safetensors")):
            with safe_open(path, framework="pt", device="cpu", backend="pread") as shard:
                self.files.update((key, path) for key in shard.keys())
        with init_empty_weights(include_buffers=False):
            self.model = AutoModelForCausalLM.from_config(cfg, dtype=torch.float16).eval()
        self.base = self.model.gpt_neox
        self.base.rotary_emb.to("cuda")
        self.resident = set()
        modules = [("gpt_neox.embed_in", self.base.embed_in), ("embed_out", self.model.embed_out),
                   ("gpt_neox.final_layer_norm", self.base.final_layer_norm)]
        self.layers = [(f"gpt_neox.layers.{i}", layer) for i, layer in enumerate(self.base.layers)]
        # Leave space for activations when choosing which weights to keep resident.
        room = max(0, free_bytes - 2400 * 2**20)
        for name, module in modules + self.layers:
            size = sum(p.numel() * 2 for p in module.parameters())
            if size <= room:
                self.load(name, module)
                self.resident.add(name)
                room -= size
        print("Pythia GPU-resident decoder layers:",
              sum(name in self.resident for name, _ in self.layers), "/", len(self.layers), flush=True)

    def load(self, name, module):
        state = {}
        for key, expected in module.named_parameters():
            tensor_name = f"{name}.{key}"
            with safe_open(self.files[tensor_name], framework="pt", device="cpu", backend="pread") as shard:
                value = shard.get_tensor(tensor_name)
                if value.shape != expected.shape:
                    raise ValueError(f"Checkpoint shape mismatch: {tensor_name}")
                state[key] = value.to(device="cuda", dtype=torch.float16)
        module.load_state_dict(state, assign=True)

    @contextmanager
    def use(self, name, module):
        if name not in self.resident:
            self.load(name, module)
        try:
            yield module
        finally:
            if name not in self.resident:
                module.to_empty(device="meta")

    @torch.inference_mode()
    def extract(self, tokenizer, sequences, microbatch=2):
        from .mimir_features import exact_row

        batches = []
        bos = tokenizer.bos_token_id if tokenizer.bos_token_id is not None else tokenizer.eos_token_id
        with self.use("gpt_neox.embed_in", self.base.embed_in) as embed:
            for i in range(0, len(sequences), microbatch):
                group = sequences[i:i + microbatch]
                width = max(map(len, group))
                ids = torch.full((len(group), width), bos, dtype=torch.long, device="cuda")
                mask = torch.zeros_like(ids)
                for j, sequence in enumerate(group):
                    ids[j, 1:len(sequence)] = torch.tensor(sequence[:-1], device="cuda")
                    mask[j, :len(sequence)] = 1
                hidden = embed(ids)
                positions = torch.arange(width, device="cuda")
                position_ids = positions.unsqueeze(0)
                causal = create_causal_mask(config=self.base.config, input_embeds=hidden, attention_mask=mask,
                                            cache_position=positions, past_key_values=None, position_ids=position_ids)
                args = dict(attention_mask=causal, position_ids=position_ids, head_mask=None, layer_past=None,
                            use_cache=False, output_attentions=False, cache_position=positions,
                            position_embeddings=self.base.rotary_emb(hidden, position_ids))
                batches.append([hidden, args, group])
        for name, layer in self.layers:
            with self.use(name, layer):
                for batch in batches:
                    batch[0] = layer(batch[0], **batch[1])[0]
        with self.use("gpt_neox.final_layer_norm", self.base.final_layer_norm) as norm:
            for batch in batches:
                batch[0] = norm(batch[0])
        rows = []
        with self.use("embed_out", self.model.embed_out) as head:
            for hidden, _, group in batches:
                logits = head(hidden)
                rows.extend(exact_row(logits[j, :len(s), :len(tokenizer)], torch.tensor(s, device="cuda"))
                            for j, s in enumerate(group))
        return rows
