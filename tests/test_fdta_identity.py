"""FDTA's Identity Adapter loss (cfg ID_EMBED_MODE fdta, default 'ours'): checked against a loop reference of the formula read from their code
(SetCriterion.loss_Identity_Adapter + InstanceLevelContrastiveLoss, github.com/Spongebobbbbbbbb/FDTA)."""
import math

import torch
import torch.nn.functional as F

from models.motip.id_embed_loss import (
    IDEmbedCriterion, IDEmbedHead, fdta_contrastive, gather_matched, giou_cxcywh_pair,
)


def _reference(z, ids, giou, tau, giou_min):
    keep = [k for k in range(len(ids)) if giou[k] >= giou_min]
    z = F.normalize(z[keep].double(), dim=-1); ids = ids[keep]; g = giou[keep].double()
    M = len(keep); total, anchors = 0.0, 0
    for i in range(M):
        pos = [j for j in range(M) if j != i and ids[j] == ids[i]]
        neg = [k for k in range(M) if k != i and ids[k] != ids[i]]
        if not pos:
            continue
        anchors += 1; acc = 0.0
        for j in pos:
            sij = float(z[i] @ z[j]) / tau
            den = math.exp(sij) + sum(math.exp(float(z[i] @ z[k]) / tau) for k in neg)
            w = 2 * float(g[i] * g[j] / (g[i] + g[j]))
            acc += -(sij - math.log(den)) * w
        total += acc / len(pos)
    return tau * total / max(1, anchors)


def test_loss_matches_the_loop_reference_and_drops_low_giou_queries():
    g = torch.Generator().manual_seed(0)
    z = torch.randn(14, 8, generator=g)
    ids = torch.tensor([0, 0, 0, 1, 1, 1, 2, 2, 3, 3, 3, 4, 5, 5])
    giou = torch.rand(14, generator=g) * 0.6 + 0.35                      # some below 0.5
    got, n, st = fdta_contrastive(z, ids, giou, tau=0.1, giou_min=0.5)
    ref = _reference(z, ids, giou, 0.1, 0.5)
    assert abs(float(got) - ref) < 1e-4 and n > 0 and st["n_tokens"] == int((giou >= 0.5).sum())


def test_edge_cases_give_connected_zero():
    z = torch.randn(4, 8, requires_grad=True)
    for ids, giou in [(torch.tensor([0, 1, 2, 3]), torch.full((4,), 0.9)),          # no positive pair
                      (torch.tensor([0, 0, 1, 1]), torch.full((4,), 0.1))]:          # every query below the quality bar
        loss, n, _ = fdta_contrastive(z, ids, giou)
        assert float(loss) == 0.0 and n == 0
        loss.backward()
    only_pos = fdta_contrastive(torch.randn(3, 8), torch.tensor([0, 0, 0]), torch.full((3,), 0.9))[0]      # no negatives: finite
    assert torch.isfinite(only_pos)


def test_higher_quality_pairs_weigh_more_and_gradient_flows():
    z = torch.nn.functional.normalize(torch.tensor([[1.0, 0.0], [0.6, 0.8], [0.0, 1.0], [0.1, 1.0]]), dim=-1).requires_grad_(True)
    ids = torch.tensor([0, 0, 1, 1])
    lo = fdta_contrastive(z, ids, torch.full((4,), 0.5))[0]
    hi = fdta_contrastive(z, ids, torch.full((4,), 0.9))[0]
    assert hi > lo
    hi.backward()
    assert z.grad.abs().sum() > 0


def test_giou_pair_matches_known_values():
    a = torch.tensor([[0.5, 0.5, 0.2, 0.2], [0.5, 0.5, 0.2, 0.2], [0.2, 0.2, 0.2, 0.2]])
    b = torch.tensor([[0.5, 0.5, 0.2, 0.2], [0.6, 0.5, 0.2, 0.2], [0.8, 0.8, 0.2, 0.2]])
    g = giou_cxcywh_pair(a, b)
    assert abs(float(g[0]) - 1.0) < 1e-6
    assert abs(float(g[1]) - 1 / 3) < 1e-5       # IoU 1/3 and the enclosing box (0.3 x 0.2) equals the union, so no penalty
    assert float(g[2]) < 0


def test_criterion_modes_head_epoch_skip_and_gather():
    c = IDEmbedCriterion({"ID_EMBED_MODE": "fdta", "ID_EMBED_MIN_EPOCH": 1})
    assert IDEmbedCriterion({}).mode == "ours" and c.mode == "fdta" and c.giou_min == 0.5
    head = IDEmbedHead(in_dim=16, hidden=16, out_dim=16, mlp3=True)
    assert sum(isinstance(m, torch.nn.Linear) for m in head.net) == 3 and any(isinstance(m, torch.nn.ReLU) for m in head.net)
    T = 2
    emb = torch.randn(T, 4, 16)
    pred = torch.tensor([[0.5, 0.5, 0.2, 0.2], [0.3, 0.3, 0.2, 0.2], [0.9, 0.9, 0.05, 0.05], [0.1, 0.1, 0.05, 0.05]]).repeat(T, 1, 1)
    idx = [(torch.tensor([0, 1]), torch.tensor([0, 1])) for _ in range(T)]
    ann = [[{"id": torch.tensor([3, 4]), "bbox": torch.tensor([[0.5, 0.5, 0.2, 0.2], [0.3, 0.3, 0.2, 0.2]])} for _ in range(T)]]
    recs = gather_matched({"outputs": emb, "pred_boxes": pred}, idx, ann, with_giou=True)
    assert recs[0]["giou"].shape == (4,) and torch.allclose(recs[0]["giou"], torch.ones(4), atol=1e-5)
    z = head(recs[0]["embeds"])
    c.epoch = 0
    t0, _ = c.loss(recs, z, torch.device("cpu"))
    assert float(t0["id_embed"]) == 0.0                      # epoch 0: skipped
    c.epoch = 1
    t1, st = c.loss(recs, z, torch.device("cpu"))
    assert float(t1["id_embed"]) > 0 and set(st) == set(c.loss(recs, z, torch.device("cpu"))[1])
    t1["total"].backward()
    assert head.net[0].weight.grad.abs().sum() > 0


def test_contamination_weights_scale_pairs_and_zero_is_identity():
    torch.manual_seed(1)
    z = torch.randn(8, 16, dtype=torch.double); ids = torch.tensor([0, 0, 0, 1, 1, 1, 2, 2]); g = torch.full((8,), 0.8, dtype=torch.double)
    base, _, _ = fdta_contrastive(z, ids, g, 0.1, 0.5)
    none, _, _ = fdta_contrastive(z, ids, g, 0.1, 0.5, contam=torch.zeros(8, dtype=torch.double), quality_pos=0.5)
    assert torch.allclose(base, none)                                   # clean masks leave the paper's loss unchanged
    c = torch.zeros(8, dtype=torch.double); c[0] = 1.0
    weighted, _, _ = fdta_contrastive(z, ids, g, 0.1, 0.5, contam=c, quality_pos=0.5)
    assert float(weighted) != float(base)
    off, _, _ = fdta_contrastive(z, ids, g, 0.1, 0.5, contam=c, quality_pos=0.0)
    assert torch.allclose(base, off)                                    # quality_pos 0 disables it
    # a contaminated query's positive pairs weigh (1 - 0.5)^... less: with all queries fully contaminated the loss is scaled by 0.25
    all_c, _, _ = fdta_contrastive(z, ids, g, 0.1, 0.5, contam=torch.ones(8, dtype=torch.double), quality_pos=0.5)
    assert abs(float(all_c) / float(base) - 0.25) < 1e-6
    z.requires_grad_(True)
    fdta_contrastive(z, ids, g, 0.1, 0.5, contam=c, quality_pos=0.5)[0].backward()
    assert z.grad is not None and torch.isfinite(z.grad).all()
