"""Depth loader / warp / batch loss for the Spatial Adapter (cfg SPATIAL_ADAPTER, default off)."""
import numpy as np
import pytest
import torch

from data import rink as _rink
from data.depth import load_sequence_depth, warp_depth
from models.motip.spatial_adapter import batch_depth_loss, lid_bin_targets

W0, H0 = 64, 32


def _col_depth():
    """16 x 8 map (1/4 of a 64 x 32 frame) whose value is the column's original-frame x centre: 2, 6, 10, ..."""
    return (torch.arange(16, dtype=torch.float32) * 4 + 2).repeat(8, 1)


def test_warp_identity_flip_resize_crop_follow_the_augmentation_record():
    d = _col_depth()
    ident = warp_depth(d, _rink.aug_init(W0, H0), (W0, H0))
    assert ident.shape == (8, 16) and torch.allclose(ident[:, 1:-1], d[:, 1:-1], atol=1e-3)
    a = _rink.aug_init(W0, H0); _rink.aug_flip(a)
    fl = warp_depth(d, a, (W0, H0))
    assert torch.allclose(fl[:, 1:-1], d.flip(-1)[:, 1:-1], atol=1e-3)               # flipped image: reversed columns
    a = _rink.aug_init(W0, H0); _rink.aug_resize(a, 128, 64)
    rs = warp_depth(d, a, (W0, H0))
    assert rs.shape == (16, 32) and rs[8, 16] == pytest.approx(33.0, abs=1.0)    # image centre keeps its depth value
    a = _rink.aug_init(W0, H0); _rink.aug_crop(a, 0, 16, 32, 32)                      # keep x in [16, 48)
    cr = warp_depth(d, a, (W0, H0))
    assert cr.shape == (8, 8) and cr[4, 0] == pytest.approx(18.0, abs=1.5) and cr[4, -1] == pytest.approx(46.0, abs=1.5)


def test_load_sequence_depth_normalises_per_sequence(tmp_path):
    (tmp_path / "train").mkdir()
    raw = np.random.RandomState(0).rand(3, 4, 5).astype(np.float16) * 40
    np.savez(tmp_path / "train" / "s.npz", depth=raw, frames=np.array(["a", "b", "c"]))
    d = load_sequence_depth(str(tmp_path), "train", "s")
    assert d.shape == (3, 4, 5) and float(d.max()) <= 255.0 and float(d.max()) > 240.0 and float(d.min()) >= 0.0
    assert load_sequence_depth(str(tmp_path), "train", "missing") is None


def test_batch_depth_loss_uses_only_frames_with_depth_and_pads_to_the_canvas():
    torch.manual_seed(0)
    B, T, bins, S = 1, 2, 10, 64
    logits = torch.randn(B * T, bins + 1, 4, 4, requires_grad=True)
    out = {"depth_logits": logits, "depth_canvas": torch.full((B * T,), float(S))}
    ann = [[{"bbox": torch.tensor([[0.5, 0.5, 0.4, 0.4]])} for _ in range(T)]]
    mask = torch.zeros(B, T, S, S, dtype=torch.bool); mask[:, :, 48:, :] = True; mask[:, :, :, 56:] = True     # image 48 x 56
    metas = [[{"gt_depth": torch.full((12, 14), 30.0)}, {}]]
    cfg = dict(num_bins=bins, dmin=1e-3, dmax=256.0, fg_weight=6.0)
    loss, n = batch_depth_loss(out, ann, metas, mask, cfg)
    assert n == 1 and loss.requires_grad
    loss.backward()
    assert logits.grad[0].abs().sum() > 0 and logits.grad[1].abs().sum() == 0          # the frame without depth gets nothing
    assert batch_depth_loss(out, ann, [[{}, {}]], mask, cfg) == (None, 0)


def test_depth_cache_is_bounded_and_reuses_entries():
    from data.depth import DepthCache
    c, calls = DepthCache(max_items=2), []
    load = lambda k: (calls.append(k), k)[1]
    for k in ['a', 'b', 'a', 'c', 'd', 'a']:
        c.get(k, lambda k=k: load(k))
    assert len(c) == 2 and calls == ['a', 'b', 'c', 'd', 'a']        # 'a' reloaded only after eviction; never more than 2 held
