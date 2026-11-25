"""End-to-end BERT recipes retained in the WikiMIA experiment archive."""

import random

import torch
import torch.nn.functional as F

from .classifier import DADPDDClassifier
from .wikimia import center_rank_inputs, roc_auc
from .mimir_init import projection_init, warm_native_head


def recipes():
    compact = dict(hidden_size=192, num_layers=2, num_heads=6, dropout=.05,
                   encoder_lr=2e-4, head_lr=4e-4, projection_lr=4e-4,
                   embeddings_lr=1e-6, beta2=.98, stops=[4, 10, 14, 18])
    return {
        "stable_terms": dict(compact, segments=1, power=.35, agreement=True),
        "matched_windows": dict(compact, segments=2, power=.5, agreement=True,
                                similarity_gain=-.65, ema_decay=.55),
        "weighted_neighbors": dict(compact, segments=1, power=.5, agreement=False, graph_weight=.8),
        "native_pos15": dict(hidden_size=768, num_layers=12, num_heads=12, dropout=0.,
                             native_head_steps=60, encoder_lr=1e-7, head_lr=2e-5,
                             projection_lr=5e-7, embeddings_lr=1.5e-6, beta2=.999, stops=[1, 2]),
    }


def build(vocab, context, cfg, device="cuda"):
    torch.manual_seed(42)
    shape = {k: cfg[k] for k in ("hidden_size", "num_layers", "num_heads", "dropout")}
    net = DADPDDClassifier(vocab, context, **shape)
    center_rank_inputs(net, .005)
    with torch.no_grad():
        if "native_head_steps" not in cfg:
            gain = cfg["hidden_size"]**-.5 / .02
            for layer in net.bert_classifier.bert.encoder.layer:
                layer.attention.self.value.weight.mul_(gain)
                layer.attention.output.dense.weight.mul_(gain)
        if "similarity_gain" in cfg:
            attention = net.bert_classifier.bert.encoder.layer[0].attention
            hidden = cfg["hidden_size"]
            tied = hidden // 2
            axes, _ = torch.linalg.qr(torch.randn(hidden, hidden, generator=torch.Generator().manual_seed(613)))
            for transform in (attention.self.query, attention.self.key):
                transform.weight[:tied].copy_(.85 * axes[:tied])
                transform.bias[:tied].zero_()
            attention.self.value.weight[:tied].copy_(axes[:tied])
            attention.output.dense.weight[:, :tied].copy_(cfg["similarity_gain"] * axes[:tied].T)
    return net.to(device)


class PackedRanks:
    def __init__(self, rows, device="cuda"):
        self.lengths = [len(row[3]) for row in rows]
        width = max(self.lengths)
        count = len(rows[0][1]) // self.lengths[0]
        token = torch.zeros(len(rows), width, count, dtype=torch.int32)
        match = torch.zeros(len(rows), width, dtype=torch.long)
        self.mass = (rows[0][2][:count] + 1).to(device)
        for i, (_, ids, scores, lexical) in enumerate(rows):
            length = len(lexical)
            token[i, :length] = ids.reshape(length, count)
            if not torch.equal(scores.view(length, count)[0], rows[0][2][:count]):
                raise ValueError("Inconsistent K=1 rank encoding")
            match[i, :length] = lexical
        self.tokens = token.to(device)
        self.match = match.to(device)
        self.mask = (torch.arange(width)[None] < torch.tensor(self.lengths)[:, None]).to(device)

    def forward(self, net, ids):
        length = max(self.lengths[i] for i in ids)
        token = self.tokens[ids, :length].long()
        w = net.input_projection
        rank = F.embedding_bag(
            token.flatten(0, 1), w.weight.T.contiguous(), mode="sum",
            per_sample_weights=self.mass.expand(token.size(0) * length, -1).contiguous(),
        ).view(len(ids), length, -1)
        position = w(net.position_embedding[:length] - 1)
        matching = w(net.matching_embedding.weight)[self.match[ids, :length]]
        cls = w(net.rank_cls + net.matching_cls).expand(len(ids), 1, -1)
        embedded = torch.cat([cls, rank + position + matching], dim=1)
        mask = F.pad(self.mask[ids, :length], (1, 0), value=True)
        return net.bert_classifier(inputs_embeds=embedded, attention_mask=mask).logits[:, 0]


def optimizer_for(net, cfg):
    groups = {}
    for name, parameter in net.named_parameters():
        role = "encoder"
        if name == "input_projection.weight":
            role = "projection"
        elif name in ("position_embedding", "matching_embedding.weight"):
            role = "embeddings"
        elif name.startswith("bert_classifier.classifier"):
            role = "head"
        decay = .01 if role != "embeddings" and parameter.ndim > 1 else 0.
        groups.setdefault((cfg[role + "_lr"], decay), []).append(parameter)
    return torch.optim.AdamW([dict(params=p, lr=lr, weight_decay=wd) for (lr, wd), p in groups.items()],
                             betas=(.9, cfg["beta2"]), fused=True)


def fit_model(rows, labels, packed, fit, val, vocab, context, cfg, epochs, microbatch):
    net = build(vocab, context, cfg)
    if "native_head_steps" in cfg:
        warm_native_head(net, rows, labels, fit, vocab, cfg["native_head_steps"])
    else:
        projection_init(net, rows, labels, fit, cfg)
    opt = optimizer_for(net, cfg)
    avg = None
    if "ema_decay" in cfg:
        avg = torch.optim.swa_utils.AveragedModel(
            net, multi_avg_fn=torch.optim.swa_utils.get_ema_multi_avg_fn(cfg["ema_decay"]))
    rng = random.Random(42)
    history = []
    gradients = {}
    for epoch in range(1, epochs + 1):
        net.train()
        order = list(fit)
        rng.shuffle(order)
        for start in range(0, len(order), 8):
            batch = order[start:start + 8]
            opt.zero_grad(set_to_none=True)
            for m in range(0, len(batch), microbatch):
                ids = batch[m:m + microbatch]
                y = torch.tensor([labels[i] for i in ids], device=net.rank_cls.device, dtype=torch.float32)
                loss = F.binary_cross_entropy_with_logits(packed.forward(net, ids), y, reduction="sum")
                (loss / len(batch)).backward()
            if not gradients:
                tracked = dict(projection=net.input_projection.weight, position=net.position_embedding,
                               matching=net.matching_embedding.weight, cls=net.rank_cls,
                               attention=net.bert_classifier.bert.encoder.layer[0].attention.self.query.weight,
                               head=net.bert_classifier.classifier.weight)
                gradients = {key: float(p.grad.norm()) for key, p in tracked.items()}
                if not all(0 < value < float("inf") for value in gradients.values()):
                    raise ValueError(f"Invalid end-to-end gradients: {gradients}")
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1., error_if_nonfinite=True)
            opt.step()
        if avg is not None and epoch >= 2:
            avg.update_parameters(net)
        predictor = avg.module if avg is not None and epoch >= 2 else net
        if val and epoch in cfg["stops"]:
            predictor.eval()
            with torch.no_grad():
                scores = torch.cat([packed.forward(predictor, val[i:i + microbatch])
                                    for i in range(0, len(val), microbatch)]).cpu().tolist()
            history.append(dict(epoch=epoch, logits=scores, auc=roc_auc([labels[i] for i in val], scores)))
    return predictor, history, gradients
