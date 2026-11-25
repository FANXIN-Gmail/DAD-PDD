"""Initialize the shared projection or CLS head from the current fitting fold."""

import torch
import torch.nn.functional as F

from .wikimia import bert_vectors


def standardized(a, b):
    noise = a.var(0, unbiased=False) / len(a) + b.var(0, unbiased=False) / len(b)
    return (a.mean(0) - b.mean(0)) / (noise + 4 / (len(a) + len(b))**2).sqrt()


def term_gain(incidence, truth, agreement):
    incidence = -torch.expm1(-incidence / .25)
    pos, neg = incidence[truth], incidence[~truth]
    strength = standardized(pos, neg).square().clamp_max(12)
    if agreement:
        rng = torch.Generator().manual_seed(621)
        effects = []
        for _ in range(4):
            a = pos[torch.randperm(len(pos), generator=rng)]
            b = neg[torch.randperm(len(neg), generator=rng)]
            effect = 2 * standardized(a[::2], b[::2]) * standardized(a[1::2], b[1::2])
            effects.append(effect.clamp(0, 12))
        strength = .25 * strength + .75 * torch.stack(effects).mean(0)
    return (.65 + .35 * strength).clamp_max(4)


@torch.no_grad()
def projection_init(net, rows, labels, fit, cfg):
    w = net.input_projection.weight
    vocab = w.size(1)
    segments = cfg["segments"]
    blocks = 1 if segments == 1 else 3
    matrix = w.new_zeros(len(fit), blocks, vocab)
    for j, i in enumerate(fit):
        pos, ids, score, match = rows[i]
        keep = pos > 0
        term = ids[keep].long().to(w.device)
        mass = (score[keep] + 1).to(w.device)
        matrix[j, 0].index_add_(0, term, mass)
        if blocks == 3:
            window = match[pos[keep].long()].long().to(w.device)
            matrix[j, 1:].flatten().index_add_(0, window * vocab + term, mass)
    truth = torch.tensor([labels[i] for i in fit], device=w.device, dtype=torch.bool)
    gain = term_gain(matrix[:, 0], truth, cfg["agreement"])
    matrix = F.normalize(matrix.flatten(0, 1).pow_(cfg["power"]).mul_(gain), dim=1)
    mix = w.new_ones(len(fit), blocks)
    if blocks == 3:
        mix[:, 0], mix[:, 1:] = .5, .25
    mix = mix.flatten() / len(fit)
    matrix.sub_(mix @ matrix).mul_(mix.sqrt()[:, None])
    eig, basis = torch.linalg.eigh((matrix @ matrix.T).double().cpu())
    rank = min(128, int((eig > 1e-7 * eig[-1]).sum()), w.size(0) - 1)
    if rank < 1:
        raise ValueError("No independent fitting-text directions")
    coords = basis[:, -rank:].float().T.to(w) @ matrix
    norms = coords.norm(dim=0)
    seen = norms > 0
    coords /= norms.clamp_min(norms[seen].median()).pow(.75)
    rotation, _ = torch.linalg.qr(torch.randn(w.size(0), rank, generator=torch.Generator().manual_seed(811)))
    columns = rotation.to(w) @ coords
    scale = w.norm(dim=0).median() / columns[:, seen].norm(dim=0).median()
    w.mul_(.15).add_(columns * scale)
    if "graph_weight" in cfg:
        neighbor_init(w, rows, fit, cfg["graph_weight"])


def neighbor_init(w, rows, fit, alpha):
    positions, tokens, values = [], [], []
    total = 0
    for i in fit:
        pos, ids, score, match = rows[i]
        keep = pos > 0
        length = len(match) - 1
        pos = pos[keep].long() - 1
        mass = (score[keep] + 1).sqrt()
        sums = torch.zeros(length).index_add_(0, pos, mass)
        positions.append(pos + total)
        tokens.append(ids[keep].long())
        values.append(mass / sums[pos].clamp_min(1e-12) / length**.5)
        total += length
    index = torch.stack([torch.cat(positions), torch.cat(tokens)]).to(w.device)
    value = torch.cat(values).to(w)
    graph = torch.sparse_coo_tensor(index, value, (total, w.size(1)), check_invariants=True).coalesce()
    vectors = w.T.contiguous()
    diagonal = w.new_zeros(w.size(1)).index_add_(0, index[1], value.square())
    local = torch.sparse.mm(graph.T.coalesce(), torch.sparse.mm(graph, vectors)) - diagonal[:, None] * vectors
    totals = w.new_zeros(total).index_add_(0, index[0], value)
    degree = torch.zeros_like(diagonal).index_add_(0, index[1], value * totals[index[0]]) - diagonal
    seen = degree > 1e-7
    fraction = (alpha * degree.clamp_min(0) / (degree.clamp_min(0) + degree[seen].median()))[:, None]
    neighbor = local * (vectors.norm(dim=1) / local.norm(dim=1).clamp_min(1e-10))[:, None]
    w.copy_(torch.where(seen[:, None], vectors + fraction * (neighbor - vectors), vectors).T)


def warm_native_head(net, rows, labels, fit, vocab, steps):
    vectors = bert_vectors(net, rows, fit, vocab, 2)
    y = torch.tensor([labels[i] for i in fit], dtype=vectors.dtype)
    center = vectors.mean(0)
    x = vectors - center
    energy = x.square().sum(1).mean().clamp_min(1e-12)
    gram = x @ x.T / energy
    alpha = torch.zeros(len(x), dtype=x.dtype, requires_grad=True)
    bias = torch.zeros((), dtype=x.dtype, requires_grad=True)
    opt = torch.optim.AdamW([dict(params=[alpha]), dict(params=[bias], weight_decay=0.)],
                            lr=.03, betas=(.9, .95), weight_decay=.01)
    for _ in range(steps):
        opt.zero_grad(set_to_none=True)
        F.binary_cross_entropy_with_logits(gram @ alpha + bias, y).backward()
        opt.step()
    with torch.no_grad():
        head = net.bert_classifier.classifier
        weight = x.T @ alpha / energy
        head.weight.copy_(weight[None])
        head.bias.copy_(bias - center @ weight)
