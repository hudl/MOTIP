"""PRIOR_QUERIES (models/motip/prior_queries.py): the decoder pre-hook, the training priors and the inference priors (CPU only)."""
import torch
import torch.nn as nn

from models.motip.prior_queries import PriorQueries, inference_priors, training_priors


class _Dec(nn.Module):
    def forward(self, tgt, memory, refpoints_unsigmoid=None, **kw):
        return tgt, refpoints_unsigmoid


def _hooked(k=4, dim=8):
    pq = PriorQueries(dim=dim, max_priors=k)
    dec = _Dec()
    pq.attach(dec)
    return pq, dec


def test_no_priors_is_identity():
    pq, dec = _hooked()
    tgt, ref = torch.randn(2, 10, 8), torch.rand(2, 10, 4)
    out_t, out_r = dec(tgt, None, refpoints_unsigmoid=ref)
    assert torch.equal(out_t, tgt) and torch.equal(out_r, ref)
    pq.set((torch.zeros(2, 0, 4), torch.zeros(2, 0, dtype=torch.bool)))      # zero priors: also identity
    out_t, out_r = dec(tgt, None, refpoints_unsigmoid=ref)
    assert torch.equal(out_t, tgt) and torch.equal(out_r, ref)


def test_valid_priors_take_the_last_slots_with_top_slot_content():
    pq, dec = _hooked(k=4)
    tgt, ref = torch.randn(2, 10, 8), torch.rand(2, 10, 4)
    boxes = torch.rand(2, 4, 4)
    valid = torch.tensor([[True, False, True, False], [False, False, False, True]])
    pq.set((boxes, valid))
    out_t, out_r = dec(tgt, None, refpoints_unsigmoid=ref)
    assert torch.equal(out_r[:, :6], ref[:, :6]) and torch.equal(out_t[:, :6], tgt[:, :6])     # other slots untouched
    for b in range(2):
        for j in range(4):
            s = 6 + j
            if valid[b, j]:
                assert torch.equal(out_r[b, s], boxes[b, j]) and torch.equal(out_t[b, s], tgt[b, 0])
            else:
                assert torch.equal(out_r[b, s], ref[b, s]) and torch.equal(out_t[b, s], tgt[b, s])
    with torch.no_grad():
        pq.delta.fill_(1.0)
    out_t, _ = dec(tgt, None, refpoints_unsigmoid=ref)
    assert torch.allclose(out_t[0, 6], tgt[0, 0] + 1.0)


def test_delta_gets_gradient_only_through_valid_slots():
    pq, dec = _hooked(k=2)
    tgt, ref = torch.randn(1, 5, 8), torch.rand(1, 5, 4)
    pq.set((torch.rand(1, 2, 4), torch.tensor([[True, False]])))
    out_t, _ = dec(tgt, None, refpoints_unsigmoid=ref)
    out_t.sum().backward()
    assert torch.allclose(pq.delta.grad, torch.ones(8))                     # one valid slot, d(sum)/d(delta) = 1 per channel


def _ann(boxes, ids):
    return {"bbox": torch.tensor(boxes, dtype=torch.float32), "id": torch.tensor(ids)}


def test_training_priors_shapes_and_cases():
    a0 = _ann([[0.2, 0.2, 0.05, 0.1], [0.5, 0.5, 0.05, 0.1], [0.8, 0.8, 0.05, 0.1]], [1, 2, 3])
    a1 = _ann([[0.21, 0.2, 0.05, 0.1], [0.5, 0.52, 0.05, 0.1]], [1, 2])     # id 3 has left
    ann = [[a0, a1]]
    g = torch.Generator().manual_seed(0)
    b, v = training_priors(ann, 6, p_none=0.0, p_drop=0.0, center_sigma=0.0, scale_sigma=0.0, p_stale=1.0, n_false=0.0, generator=g)
    assert b.shape == (1, 2, 6, 4) and v.shape == (1, 2, 6)
    assert v[0, 0].sum() == 3 and v[0, 1].sum() == 3                         # frame 1: 2 GT + the stale id 3
    got = {tuple(round(x, 3) for x in r.tolist()) for r in b[0, 1][v[0, 1]]}
    assert (0.8, 0.8, 0.05, 0.1) in got and (0.21, 0.2, 0.05, 0.1) in got
    b, v = training_priors(ann, 6, p_none=1.0, p_drop=0.0, center_sigma=0.0, scale_sigma=0.0, p_stale=1.0, n_false=0.0, generator=g)
    assert not v.any()
    b, v = training_priors(ann, 2, p_none=0.0, p_drop=0.0, center_sigma=0.2, scale_sigma=0.1, p_stale=1.0, n_false=3.0, generator=g)
    assert v.sum(-1).max() <= 2 and (b[v][:, 2:] > 0).all() and (b[v] >= 0).all() and (b[v] <= 1).all()
    g1, g2 = torch.Generator().manual_seed(5), torch.Generator().manual_seed(5)
    kw = dict(p_none=0.3, p_drop=0.3, center_sigma=0.2, scale_sigma=0.1, p_stale=0.5, n_false=1.0)
    r1, r2 = training_priors(ann, 6, generator=g1, **kw), training_priors(ann, 6, generator=g2, **kw)
    assert torch.equal(r1[0], r2[0]) and torch.equal(r1[1], r2[1])           # deterministic given the generator


def test_inference_priors_threshold_and_cap():
    logits = torch.full((1, 6, 2), -10.0)
    logits[0, [1, 3, 4], 0] = torch.tensor([3.0, 0.5, 1.0])                  # sigmoid 0.95, 0.62, 0.73
    out = {"pred_logits": logits, "pred_boxes": torch.arange(24, dtype=torch.float32).reshape(1, 6, 4) / 24}
    b, v = inference_priors(out, num_classes=1, k=2, thresh=0.6)
    assert v.tolist() == [[True, True]] and torch.equal(b[0, 0], out["pred_boxes"][0, 1]) and torch.equal(b[0, 1], out["pred_boxes"][0, 4])
    b, v = inference_priors(out, num_classes=1, k=5, thresh=0.9)
    assert v.sum() == 1


def test_inference_priors_nms_drops_duplicates_only():
    logits = torch.full((1, 4, 1), 3.0)
    logits[0, 1, 0] = 2.0
    boxes = torch.tensor([[[0.5, 0.5, 0.1, 0.2], [0.501, 0.5, 0.1, 0.2], [0.53, 0.5, 0.1, 0.2], [0.2, 0.2, 0.1, 0.2]]])
    b, v = inference_priors({"pred_logits": logits, "pred_boxes": boxes}, num_classes=1, k=5, thresh=0.5, nms=0.8)
    kept = {tuple(round(x, 3) for x in r.tolist()) for r in b[0][v[0]]}
    assert v.sum() == 3 and (0.501, 0.5, 0.1, 0.2) not in kept     # the lower-scored near-copy goes, the IoU-0.54 neighbour stays
