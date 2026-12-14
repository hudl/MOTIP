"""Tests for the FDTA-style Spatial Adapter port (models/motip/spatial_adapter.py, cfg SPATIAL_ADAPTER, default off)."""
import pytest
import torch
import torch.nn as nn

from models.motip.spatial_adapter import (
    DepthPredictor, SpatialAdapter, ddn_loss, lid_bin_size, lid_bin_targets, lid_bin_values,
)


def test_lid_bins_match_fdta_formulas_and_round_trip():
    n, lo, hi = 150, 1e-3, 256.0
    size = lid_bin_size(n, lo, hi)
    assert size == pytest.approx(2 * (hi - lo) / (n * (n + 1)))
    v = lid_bin_values(n, lo, hi)
    assert v.shape == (n + 1,) and v[-1] == hi and torch.all(v[1:] > v[:-1])
    # each representative value falls in its own bin; edges are depth_min + size * i * (i + 1) / 2
    assert torch.equal(lid_bin_targets(v[:-1] + 1e-3, n, lo, hi), torch.arange(n))   # table entries are the lower bin edges (FDTA)
    edge = lo + size * 40 * 41 / 2
    assert lid_bin_targets(torch.tensor([edge + 1e-3]), n, lo, hi).item() == 40
    # invalid pixels (0 / negative / above dmax / NaN) go to the extra class
    bad = torch.tensor([0.0, -1.0, 300.0, float("nan")])
    assert torch.equal(lid_bin_targets(bad, n, lo, hi), torch.full((4,), n))


def test_ddn_loss_foreground_weighting_and_learning_signal():
    n = 20
    depth = torch.full((1, 16, 16), 50.0)
    logits = torch.zeros(1, n + 1, 8, 8, requires_grad=True)
    box = [torch.tensor([[2.0, 2.0, 6.0, 6.0]])]
    base = ddn_loss(logits, depth, box, n, 1e-3, 256.0, fg_weight=1.0)
    heavy = ddn_loss(logits, depth, box, n, 1e-3, 256.0, fg_weight=6.0)
    assert torch.allclose(base, heavy, rtol=1e-4)        # uniform loss everywhere: the weighted mean does not move
    tgt = lid_bin_targets(torch.tensor(50.0), n, 1e-3, 256.0).item()
    good = torch.zeros(1, n + 1, 8, 8); good[:, tgt] = 8.0
    assert ddn_loss(good, depth, box, n, 1e-3, 256.0) < 0.05 * base
    base.backward()
    assert logits.grad.abs().sum() > 0
    # a wrong prediction inside the box costs more with a heavier foreground weight than outside it
    wrong_in = good.clone(); wrong_in[:, tgt, 2:6, 2:6] = 0.0
    wrong_out = good.clone(); wrong_out[:, tgt, 0:2, 0:2] = 0.0
    assert ddn_loss(wrong_in, depth, box, n, 1e-3, 256.0) > ddn_loss(wrong_out, depth, box, n, 1e-3, 256.0)


def test_depth_predictor_shapes_and_padding_mask():
    p = DepthPredictor(hidden=32, num_bins=10, dmin=1e-3, dmax=64.0)
    src = torch.randn(2, 32, 6, 8); pos = torch.randn(2, 32, 6, 8)
    mask = torch.zeros(2, 6, 8, dtype=torch.bool); mask[1, :, 6:] = True
    logits, mem, kpm = p(src, mask, pos)
    assert logits.shape == (2, 11, 6, 8) and mem.shape == (2, 48, 32) and kpm.shape == (2, 48)
    assert torch.isfinite(mem).all()


class _FakeLayer(nn.Module):
    """Stand-in for rfdetr's TransformerDecoderLayer with the attributes forward_post reads."""
    group_detr = 1

    def __init__(self, d=32):
        super().__init__()
        self.self_attn = nn.MultiheadAttention(d, 4, batch_first=True)
        self.norm1, self.norm2, self.norm3 = nn.LayerNorm(d), nn.LayerNorm(d), nn.LayerNorm(d)
        self.dropout1 = self.dropout2 = self.dropout3 = self.dropout = nn.Identity()
        self.linear1, self.linear2 = nn.Linear(d, 64), nn.Linear(64, d)
        self.activation = torch.relu
        self.lin_ca = nn.Linear(d, d)

    def with_pos_embed(self, t, pos):
        return t if pos is None else t + pos

    def cross_attn(self, q, ref, mem, shapes, start, kpm):
        return self.lin_ca(q)

    def forward_post(self, tgt, memory, tgt_mask=None, memory_mask=None, tgt_key_padding_mask=None,
                     memory_key_padding_mask=None, pos=None, query_pos=None, query_sine_embed=None, is_first=False,
                     reference_points=None, spatial_shapes=None, level_start_index=None):
        q = k = tgt + query_pos
        tgt = self.norm1(tgt + self.self_attn(q, k, tgt, need_weights=False)[0])
        tgt = self.norm2(tgt + self.cross_attn(self.with_pos_embed(tgt, query_pos), reference_points, memory, spatial_shapes, level_start_index, memory_key_padding_mask))
        return self.norm3(tgt + self.linear2(self.activation(self.linear1(tgt))))


class _FakeTransformer(nn.Module):
    def __init__(self, d=32, n_layers=2):
        super().__init__()
        self.decoder = nn.Module()
        self.decoder.layers = nn.ModuleList(_FakeLayer(d) for _ in range(n_layers))

    def forward(self, srcs, masks, pos_embeds, refpoint_embed=None, query_feat=None):
        tgt = torch.zeros(srcs[0].shape[0], 5, 32) + 0.1
        qpos = torch.ones_like(tgt) * 0.05
        for layer in self.decoder.layers:
            tgt = layer.forward_post(tgt, None, query_pos=qpos)
        return tgt


class _FakeDetr(nn.Module):
    def __init__(self):
        super().__init__()
        self.transformer = _FakeTransformer()


def test_patch_is_identity_at_init_and_depth_context_only_during_forward():
    torch.manual_seed(0)
    srcs = [torch.randn(2, 32, 6, 8)]; masks = [torch.zeros(2, 6, 8, dtype=torch.bool)]; pos = [torch.randn(2, 32, 6, 8)]
    ref = _FakeDetr().eval()
    out_ref = ref.transformer(srcs, masks, pos)
    det = _FakeDetr(); det.load_state_dict(ref.state_dict()); det.eval()
    ad = SpatialAdapter(det, hidden=32, num_bins=10, dmax=64.0, nhead=4).eval()
    out = det.transformer(srcs, masks, pos)
    # norm_depth(tgt + 0) is a LayerNorm of an already-normalised tensor: identical up to its eps
    assert torch.allclose(out, out_ref, atol=1e-3)
    assert ad.last is not None and ad.last["logits"].shape == (2, 11, 6, 8)
    assert all(l._depth_ctx is None for l in det.transformer.decoder.layers)
    assert any(n.startswith("spatial_adapter.") for n, _ in det.named_parameters())


def test_depth_branch_trains_and_decoder_uses_depth_once_unfrozen():
    torch.manual_seed(1)
    det = _FakeDetr().train()
    ad = SpatialAdapter(det, hidden=32, num_bins=10, dmax=64.0, nhead=4)
    srcs = [torch.randn(2, 32, 6, 8)]; masks = [torch.zeros(2, 6, 8, dtype=torch.bool)]; pos = [torch.randn(2, 32, 6, 8)]
    out = det.transformer(srcs, masks, pos)
    loss = ddn_loss(ad.last["logits"], torch.full((2, 12, 16), 20.0), [torch.tensor([[1.0, 1.0, 4.0, 4.0]])] * 2, 10, 1e-3, 64.0) + out.pow(2).mean()
    loss.backward()
    layer = det.transformer.decoder.layers[0]
    assert layer.cross_attn_depth.out_proj.weight.grad is not None       # zero-init weight still receives gradient
    assert ad.predictor.depth_classifier.weight.grad.abs().sum() > 0
    # the source map is detached: no gradient reaches it
    assert srcs[0].grad is None
