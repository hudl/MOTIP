"""Tests for the mask / depth extensions of the identity loss: ID_EMBED_QUALITY (visibility-weighted SupCon) and ORDER_LOSS
(pairwise nearness rank from exclusive-mask depth), both training-only and default off."""
import math

import pytest
import torch

from data.rink import load_gt_vis
from models.motip.id_embed_loss import (
    IDEmbedCriterion, IDEmbedHead, gather_matched, supcon_weighted, window_id_embed_loss, window_order_loss,
)


def _toy(n_ids=3, per=4, dim=8, seed=0):
    g = torch.Generator().manual_seed(seed)
    ids = torch.arange(n_ids).repeat_interleave(per)
    frames = torch.arange(per).repeat(n_ids)
    z = torch.nn.functional.normalize(torch.randn(n_ids * per, dim, generator=g), dim=-1)
    boxes = torch.tensor([[0.5, 0.5, 0.2, 0.4]]).repeat(n_ids * per, 1)      # everyone overlaps everyone
    return z, ids, frames, boxes


def test_gt_vis_loader(tmp_path):
    p = tmp_path / "gt_vis.txt"
    p.write_text("1,3,0.2500,12.5,0.900\n1,4,0.0000,nan,0.000\n2,3,0.1000,11.0,0.800\n")
    v = load_gt_vis(str(p))
    assert v[1][3] == (0.25, 12.5, 0.9) and v[2][3][0] == 0.1
    assert math.isnan(v[1][4][1]) and v[1][4][2] == 0.0
    assert load_gt_vis(str(tmp_path / "missing.txt")) is None


def test_quality_with_zero_contamination_equals_plain_loss():
    z, ids, frames, boxes = _toy()
    plain, _ = window_id_embed_loss(z, ids, frames, boxes)
    q, _ = window_id_embed_loss(z, ids, frames, boxes, contam=torch.zeros(len(ids)), quality_pos=0.5, quality_neg=1.0)
    assert torch.allclose(plain["id_embed"], q["id_embed"], atol=1e-6)


def test_quality_changes_the_loss_when_contaminated_and_is_off_without_weights():
    z, ids, frames, boxes = _toy()
    c = torch.rand(len(ids), generator=torch.Generator().manual_seed(1))
    plain, _ = window_id_embed_loss(z, ids, frames, boxes)
    off, _ = window_id_embed_loss(z, ids, frames, boxes, contam=c, quality_pos=0.0, quality_neg=0.0)
    on, _ = window_id_embed_loss(z, ids, frames, boxes, contam=c, quality_pos=0.5, quality_neg=1.0)
    assert torch.allclose(plain["id_embed"], off["id_embed"], atol=1e-6)
    assert not torch.allclose(plain["id_embed"], on["id_embed"], atol=1e-4)


def test_contaminated_hard_negative_weighs_more():
    # two players, near each other; the more contaminated the pair, the larger the loss when they look alike
    z = torch.nn.functional.normalize(torch.tensor([[1.0, 0.1], [1.0, 0.1], [1.0, -0.1], [1.0, -0.1]]), dim=-1)
    ids = torch.tensor([0, 0, 1, 1]); frames = torch.tensor([0, 1, 0, 1]); boxes = torch.tensor([[0.5, 0.5, 0.3, 0.5]]).repeat(4, 1)
    lo, _ = window_id_embed_loss(z, ids, frames, boxes, contam=torch.zeros(4), quality_pos=0.0, quality_neg=1.0)
    hi, _ = window_id_embed_loss(z, ids, frames, boxes, contam=torch.ones(4), quality_pos=0.0, quality_neg=1.0)
    assert hi["id_embed"] > lo["id_embed"]


def test_quality_pos_downweights_contaminated_positives():
    # anchor 0's positives: a clean one (aligned) and a contaminated one (misaligned); the contaminated positive's loss counts less
    z = torch.nn.functional.normalize(torch.tensor([[1.0, 0.0], [1.0, 0.05], [0.0, 1.0], [0.0, 1.0]]), dim=-1)
    pos = torch.tensor([[0, 1, 1, 0], [1, 0, 0, 0], [1, 0, 0, 0], [0, 0, 0, 0]], dtype=torch.bool)
    neg_w = torch.ones(4, 4)
    base, _ = supcon_weighted(z, pos, neg_w, 0.1)
    w = torch.ones(4, 4); w[0, 2] = 0.1; w[2, 0] = 0.1
    weighted, _ = supcon_weighted(z, pos, neg_w, 0.1, pos_weight=w)
    assert weighted < base      # the badly aligned (contaminated) positive no longer dominates


def test_order_loss_counts_only_confident_overlapping_clear_gap_same_frame_pairs():
    s = torch.tensor([2.0, -2.0, 0.5, 0.5, 1.0, -1.0])
    frames = torch.tensor([0, 0, 1, 1, 2, 2])
    boxes = torch.tensor([[0.5, 0.5, 0.2, 0.4]] * 5 + [[0.9, 0.9, 0.05, 0.05]])      # last box far from its partner
    depth = torch.tensor([30.0, 10.0, 20.0, 15.0, 50.0, 10.0])
    conf = torch.tensor([0.9, 0.9, 0.9, 0.9, 0.9, 0.9])
    loss, n, correct = window_order_loss(s, frames, boxes, depth, conf, gap=10.0, min_conf=0.5, min_iou=0.1)
    assert n == 1 and correct == 1 and loss < 0.2      # frame 0 only: gap 20 > 10; frame 1 gap 5; frame 2 no overlap
    loss_lo, n2, _ = window_order_loss(s, frames, boxes, depth, torch.tensor([0.9, 0.3, 0.9, 0.9, 0.9, 0.9]), 10.0, 0.5, 0.1)
    assert n2 == 0 and float(loss_lo) == 0.0
    # reversed scores are penalised, and the loss is differentiable
    s2 = (-s).clone().requires_grad_(True)
    l2, _, c2 = window_order_loss(s2, frames, boxes, depth, conf, 10.0, 0.5, 0.1)
    l2.backward()
    assert c2 == 0 and l2 > loss and s2.grad is not None


def test_order_nan_depth_is_ignored():
    s = torch.tensor([1.0, -1.0]); frames = torch.tensor([0, 0]); boxes = torch.tensor([[0.5, 0.5, 0.2, 0.4]] * 2)
    loss, n, _ = window_order_loss(s, frames, boxes, torch.tensor([float("nan"), 5.0]), torch.tensor([0.9, 0.9]))
    assert n == 0 and float(loss) == 0.0


def test_head_with_order_adds_one_column_and_keeps_unit_vectors():
    h = IDEmbedHead(in_dim=16, hidden=32, out_dim=8, order=True)
    out = h(torch.randn(5, 16))
    assert out.shape == (5, 9) and torch.allclose(out[:, :8].norm(dim=-1), torch.ones(5), atol=1e-5)
    assert IDEmbedHead(in_dim=16, hidden=32, out_dim=8)(torch.randn(5, 16)).shape == (5, 8)


def _fake_batch(contam=0.0, order=True):
    # one window, 2 players x 3 sampled steps, 6 matched queries; embeddings need grad
    emb = torch.randn(6, 16, requires_grad=True)
    ids = torch.tensor([3, 4, 3, 4, 3, 4]); frames = torch.tensor([0, 0, 1, 1, 2, 2])
    boxes = torch.tensor([[0.5, 0.5, 0.2, 0.4]]).repeat(6, 1)
    depth = torch.tensor([30.0, 10.0] * 3)
    vis = torch.stack([torch.full((6,), contam), depth, torch.full((6,), 0.9)], dim=1)
    rec = {"embeds": emb, "ids": ids, "frames": frames, "boxes": boxes, "rink_xy": None, "teams": None, "vis": vis}
    return emb, [rec]


def test_criterion_end_to_end_with_both_terms_and_gradient():
    head = IDEmbedHead(in_dim=16, hidden=32, out_dim=8, order=True)
    c = IDEmbedCriterion({"ID_EMBED_QUALITY": True, "ORDER_LOSS": True, "ORDER_LOSS_WEIGHT": 0.5})
    emb, recs = _fake_batch(contam=0.3)
    terms, stats = c.loss(recs, head(emb), torch.device("cpu"))
    assert {"id_embed", "order", "total"} <= set(terms) and stats["order_n_pairs"] == 3.0
    terms["total"].backward()
    assert emb.grad is not None and emb.grad.abs().sum() > 0 and head.order[0].weight.grad.abs().sum() > 0


def test_criterion_defaults_are_off_and_unchanged():
    c = IDEmbedCriterion({})
    assert c.quality is False and c.order is False
    head = IDEmbedHead(in_dim=16, hidden=32, out_dim=8)
    emb, recs = _fake_batch()
    terms, stats = c.loss(recs, head(emb), torch.device("cpu"))
    assert "order" not in terms and "order_acc" not in stats


def test_gather_matched_reads_gt_vis_with_neutral_fallback():
    T = 2
    emb = torch.randn(T, 4, 8)
    idx = [(torch.tensor([0, 1]), torch.tensor([0, 1])) for _ in range(T)]
    ann = [[{"id": torch.tensor([3, 4]), "bbox": torch.tensor([[0.5, 0.5, 0.2, 0.2]] * 2)} for _ in range(T)]]
    metas = [[{"gt_vis": {3: (0.4, 12.0, 0.9)}}, {"gt_vis": {}}]]
    recs = gather_matched({"outputs": emb}, idx, ann, metas=metas)
    v = recs[0]["vis"]
    assert v.shape == (4, 3) and torch.allclose(v[0], torch.tensor([0.4, 12.0, 0.9]))
    assert v[1, 2] == 0.0 and math.isnan(float(v[1, 1])) and v[3, 0] == 0.0       # id 4 / empty frame: neutral
    assert gather_matched({"outputs": emb}, idx, ann, metas=[[{}, {}]])[0]["vis"] is None
