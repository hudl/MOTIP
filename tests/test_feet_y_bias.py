"""Tests for the front/behind (signed feet-y) attention bias of the ID decoder (cfg FEET_Y_BIAS, models/motip/feet_y_bias.py).

Off by default. Zero-init: a decoder with the bias is exactly the decoder without it at step 0, alone or next to the
rink-distance bias. A pair where either box has no height (masked slot) gets exactly zero. The bias depends on the signed
feet-y offset in box heights only (not on x, not on a common zoom of both boxes).
"""
import pytest
import torch
import torch.nn as nn

from models.motip.feet_y_bias import DEFAULT_KNOTS_H, FeetYBias, feet_y_offset, signed_interp
from models.motip.id_decoder import IDDecoder
from train import get_param_groups

K = 8


def _decoder(fy=True, rink=False, dim=16, layers=3, seed=0, **fy_kw):
    torch.manual_seed(seed)
    return IDDecoder(feature_dim=dim, id_dim=dim, ffn_dim_ratio=2, num_layers=layers, head_dim=8, num_id_vocabulary=K,
                     rel_pe_length=10, use_aux_loss=False, use_shared_aux_head=True,
                     rink_dist_bias=({} if rink else None), feet_y_bias=(fy_kw if fy else None))


def _seq(dim=16, B=1, G=2, T=3, N=4, seed=0):
    g = torch.Generator().manual_seed(seed)
    s = {
        "trajectory_features": torch.randn(B, G, T, N, dim, generator=g),
        "unknown_features": torch.randn(B, G, T, N, dim, generator=g),
        "trajectory_id_labels": torch.randint(0, K, (B, G, T, N), generator=g),
        "unknown_id_labels": torch.randint(0, K + 1, (B, G, T, N), generator=g),
        "trajectory_times": torch.arange(T)[None, None, :, None].expand(B, G, T, N).contiguous(),
        "unknown_times": torch.arange(T)[None, None, :, None].expand(B, G, T, N).contiguous(),
        "trajectory_masks": torch.rand(B, G, T, N, generator=g) < 0.2,
        "unknown_masks": torch.rand(B, G, T, N, generator=g) < 0.2,
        "trajectory_rink_xy": torch.rand(B, G, T, N, 2, generator=g) * 8 - 4,
        "unknown_rink_xy": torch.rand(B, G, T, N, 2, generator=g) * 8 - 4,
    }
    for k in ("trajectory", "unknown"):
        bx = torch.rand(B, G, T, N, 4, generator=g) * 0.5 + 0.2
        bx[..., 2:] = bx[..., 2:] * 0.3                       # w, h in [0.06, 0.21]
        bx[s[f"{k}_masks"]] = 0.0                              # masked slots: zero boxes, as prepare_for_motip / the tracker
        s[f"{k}_boxes"] = bx
    return s


def _poke(dec, seed=1, scale=1.0):
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        dec.feet_y_bias.cross.copy_(torch.randn(dec.feet_y_bias.cross.shape, generator=g) * scale)
        if dec.feet_y_bias.self_ is not None:
            dec.feet_y_bias.self_.copy_(torch.randn(dec.feet_y_bias.self_.shape, generator=g) * scale)


def test_default_off_no_params():
    dec = _decoder(fy=False)
    assert dec.feet_y_bias is None
    assert not any("feet_y_bias" in n for n, _ in dec.named_parameters())


def test_building_the_bias_does_not_move_the_rng_nor_the_other_params():
    a, b = _decoder(fy=False, rink=True), _decoder(fy=True, rink=True)
    sa, sb = a.state_dict(), b.state_dict()
    for k, v in sa.items():
        assert torch.equal(v, sb[k]), k
    assert set(sb) - set(sa) == {"feet_y_bias.cross", "feet_y_bias.self_"}


@pytest.mark.parametrize("rink", [False, True])
@pytest.mark.parametrize("train", [False, True])
@pytest.mark.parametrize("ckpt", [False, True])
def test_zero_init_is_identity(rink, train, ckpt):
    a, b = _decoder(fy=False, rink=rink), _decoder(fy=True, rink=rink)
    a.train(train), b.train(train)
    s = _seq()
    la = a(dict(s), use_decoder_checkpoint=ckpt)[0]
    lb = b(dict(s), use_decoder_checkpoint=ckpt)[0]
    assert torch.isfinite(lb).all()
    assert torch.allclose(la, lb, atol=1e-6, rtol=0), (la - lb).abs().max()


def test_nonzero_tables_change_logits_checkpoint_matches_and_gradients_reach_both_tables():
    dec = _decoder(fy=True, rink=True)
    _poke(dec)
    s = _seq()
    base = _decoder(fy=False, rink=True)(dict(s), use_decoder_checkpoint=False)[0]
    l0 = dec(dict(s), use_decoder_checkpoint=False)[0]
    l1 = dec(dict(s), use_decoder_checkpoint=True)[0]
    assert (l0 - base).abs().max() > 1e-3
    assert torch.allclose(l0, l1, atol=1e-6, rtol=0)
    # from zero init, the tables still get a gradient (the bias enters the attention logits additively)
    dec = _decoder(fy=True)
    dec.train()
    dec(dict(_seq()), use_decoder_checkpoint=False)[0].square().sum().backward()
    assert dec.feet_y_bias.cross.grad.abs().sum() > 0 and dec.feet_y_bias.self_.grad.abs().sum() > 0


def test_self_attn_bias_can_be_switched_off():
    dec = _decoder(fy=True, self_attn=False)
    assert dec.feet_y_bias.self_ is None
    _poke(dec)
    assert torch.isfinite(dec(dict(_seq()), use_decoder_checkpoint=False)[0]).all()


def test_offset_sign_units_and_invalid():
    # query feet at 0.5 + 0.1 = 0.6; key A feet 0.55 + 0.1 = 0.65 (lower = nearer the camera), mean height 0.2 -> +0.25
    q = torch.tensor([[[0.3, 0.5, 0.05, 0.2]]])
    k = torch.tensor([[[0.9, 0.55, 0.05, 0.2], [0.3, 0.45, 0.05, 0.2], [0.0, 0.0, 0.0, 0.0]]])
    s, valid = feet_y_offset(q, k)
    assert torch.allclose(s[0, 0, :2], torch.tensor([0.25, -0.25]))
    assert valid[0, 0].tolist() == [True, True, False] and s[0, 0, 2] == 0.0
    # independent of x
    s2, _ = feet_y_offset(q.clone().index_fill_(-1, torch.tensor([0]), 0.0), k)
    assert torch.allclose(s, s2)
    # a common zoom (all y and h scaled by 2 about y = 0) leaves the offset in box heights unchanged
    z = lambda b: b * torch.tensor([1.0, 2.0, 1.0, 2.0])
    s3, _ = feet_y_offset(z(q), z(k))
    assert torch.allclose(s, s3)


def test_interpolation_hand_values_clamping_and_layout():
    kn = torch.tensor(DEFAULT_KNOTS_H)
    s = torch.tensor([[[0.0, 0.1, -0.4, 9.0, -9.0]]])
    lo, frac, valid = signed_interp(s, torch.ones_like(s, dtype=torch.bool), kn)
    x = kn[lo] + frac * (kn[lo + 1] - kn[lo])
    assert torch.allclose(x, torch.tensor([[[0.0, 0.1, -0.4, 4.0, -4.0]]]))
    m = FeetYBias(num_layers=2, n_heads=3)
    with torch.no_grad():
        m.cross[1] = torch.arange(len(DEFAULT_KNOTS_H), dtype=torch.float32)[:, None] * torch.tensor([1.0, 10.0, 100.0])
    q = torch.tensor([[[0.3, 0.5, 0.05, 0.2]], [[0.3, 0.5, 0.05, 0.2]]])          # B = 2, Lq = 1
    k = torch.tensor([[[0.3, 0.5, 0.05, 0.2], [0.0, 0.0, 0.0, 0.0]],              # offset 0 -> knot 10; masked -> 0
                      [[0.3, 0.6, 0.05, 0.2], [0.3, 0.3, 0.05, 0.2]]])            # +0.5 -> knot 14; -1.0 -> knot 4
    b = m.cross_bias(1, m.interp(q, k))                                           # (B * H, Lq, Lk), head-minor
    assert b.shape == (6, 1, 2)
    assert torch.allclose(b[:3, 0, 0], torch.tensor([10.0, 100.0, 1000.0])) and (b[:3, 0, 1] == 0).all()
    assert torch.allclose(b[3:, 0], torch.tensor([[14.0, 4.0], [140.0, 40.0], [1400.0, 400.0]]))


def test_param_groups_for_new_params():
    class _M(nn.Module):
        def __init__(self):
            super().__init__()
            self.id_decoder = _decoder(fy=True, rink=True)
            self.other = nn.Linear(2, 2)
    cfg = dict(DETR_FRAMEWORK="rf_detr", LR=1e-4, WEIGHT_DECAY=5e-4, LR_LINEAR_PROJ_NAMES=[], LR_LINEAR_PROJ_SCALE=1.0,
               LR_DICTIONARY_NAMES=[], LR_DICTIONARY_SCALE=1.0, LR_RINK_DIST_BIAS_SCALE=50.0, LR_FEET_Y_BIAS_SCALE=30.0)
    m = _M()
    groups = get_param_groups(m, cfg)
    by_id = {id(g["params"]): g for g in groups}
    named = dict(m.named_parameters())
    for n in ("id_decoder.feet_y_bias.cross", "id_decoder.feet_y_bias.self_"):
        g = by_id[id(named[n])]
        assert g["lr"] == pytest.approx(3e-3) and g["weight_decay"] == 0.0
    for n in ("id_decoder.rink_dist_bias.cross", "id_decoder.rink_dist_bias.self_"):
        assert by_id[id(named[n])]["lr"] == pytest.approx(5e-3)
    assert sorted(id(g["params"]) for g in groups) == sorted(id(p) for p in m.parameters())
