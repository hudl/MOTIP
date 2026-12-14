"""FDTA-style Temporal Adapter (cfg TEMPORAL_ADAPTER, default off): causal transformer over each track's history of embeddings."""
import pytest
import torch
import torch.nn as nn

from models.motip.motip import MOTIP
from models.motip.temporal_adapter import TemporalAdapter, sine_positions


def _seq(B=1, G=2, T=6, N=3, C=32, missing=None, seed=0):
    g = torch.Generator().manual_seed(seed)
    feats = torch.randn(B, G, T, N, C, generator=g)
    masks = torch.zeros(B, G, T, N, dtype=torch.bool) if missing is None else missing
    return {"trajectory_features": feats, "trajectory_masks": masks}


def _ta(gate=1.0, **kw):
    torch.manual_seed(0)
    return TemporalAdapter(d_model=32, nhead=4, ffn=64, dropout=0.0, num_layers=2, gate_init=gate, **kw).eval()


def test_gate_zero_is_the_identity_and_keeps_shapes():
    s = _seq()
    x0 = s["trajectory_features"].clone()
    out = _ta(gate=0.0)(s)["trajectory_features"]
    assert out.shape == x0.shape and torch.equal(out, x0)
    assert not torch.allclose(_ta(gate=1.0)(_seq())["trajectory_features"], x0)


def test_causal_a_later_step_never_changes_an_earlier_output():
    ta = _ta()
    a, b = _seq(), _seq()
    b["trajectory_features"][:, :, 4:] += 5.0                      # perturb steps 4 and 5
    oa, ob = ta(a)["trajectory_features"], ta(b)["trajectory_features"]
    assert torch.allclose(oa[:, :, :4], ob[:, :, :4], atol=1e-5)
    assert not torch.allclose(oa[:, :, 4:], ob[:, :, 4:], atol=1e-3)


def test_missing_steps_are_not_attended_and_keep_their_input():
    miss = torch.zeros(1, 2, 6, 3, dtype=torch.bool)
    miss[:, :, 2, :] = True
    ta = _ta()
    a, b = _seq(missing=miss.clone()), _seq(missing=miss.clone())
    b["trajectory_features"][:, :, 2] += 7.0                        # garbage in the missing step
    oa, ob = ta(a)["trajectory_features"], ta(b)["trajectory_features"]
    keep = ~miss[..., None]
    assert torch.allclose(torch.where(keep, oa, torch.zeros_like(oa)), torch.where(keep, ob, torch.zeros_like(ob)), atol=1e-5)   # observed steps ignore it
    assert torch.equal(ob[:, :, 2], b["trajectory_features"][:, :, 2])                                                        # missing step untouched


def test_tracks_are_independent_and_edge_shapes_pass_through():
    ta = _ta()
    a, b = _seq(), _seq()
    b["trajectory_features"][:, :, :, 1] += 3.0                      # change track 1 only
    oa, ob = ta(a)["trajectory_features"], ta(b)["trajectory_features"]
    assert torch.allclose(oa[:, :, :, 0], ob[:, :, :, 0], atol=1e-5) and not torch.allclose(oa[:, :, :, 1], ob[:, :, :, 1], atol=1e-3)
    for shape in [(1, 1, 0, 3), (1, 1, 4, 0)]:
        s = {"trajectory_features": torch.randn(*shape, 32), "trajectory_masks": torch.zeros(*shape, dtype=torch.bool)}
        assert ta(s)["trajectory_features"].shape == (*shape, 32)
    one = _seq(T=1)
    assert ta(one)["trajectory_features"].shape == (1, 2, 1, 3, 32)


def test_max_steps_encodes_only_the_most_recent_steps():
    ta = _ta(max_steps=3)
    s = _seq(T=6)
    x0 = s["trajectory_features"].clone()
    out = ta(s)["trajectory_features"]
    assert torch.equal(out[:, :, :3], x0[:, :, :3]) and not torch.allclose(out[:, :, 3:], x0[:, :, 3:])


def test_gradients_gate_first_then_encoder():
    ta = _ta(gate=0.0).train()
    s = _seq()
    s["trajectory_features"].requires_grad_(True)
    ta(s)["trajectory_features"].pow(2).sum().backward()
    assert ta.gate.grad.abs().sum() > 0                                                     # the zero gate learns first
    assert all(p.grad is None or p.grad.abs().sum() == 0 for n, p in ta.named_parameters() if n != "gate")
    ta2 = _ta(gate=1.0).train()
    s2 = _seq()
    ta2(s2)["trajectory_features"].pow(2).sum().backward()
    assert ta2.layers[0].attn.in_proj_weight.grad.abs().sum() > 0


def test_sine_positions_start_at_one():
    pe = sine_positions(4, 8, "cpu", torch.float32)
    assert pe.shape == (1, 4, 8) and abs(float(pe[0, 0, 0]) - float(torch.sin(torch.tensor(1.0)))) < 1e-6 and abs(float(pe[0, 0, 1]) - float(torch.cos(torch.tensor(1.0)))) < 1e-6


class _Stub(nn.Module):
    num_id_vocabulary = 8
    feature_dim = 32


class _Detr(nn.Module):
    def __init__(self):
        super().__init__()
        self.p = nn.Linear(1, 1)


def test_wrapped_into_the_model_applies_before_trajectory_modeling_and_is_off_by_default():
    class _TM(nn.Module):
        def forward(self, seq_info):
            seq_info["seen"] = seq_info["trajectory_features"].clone()
            return seq_info
    def build(ta):
        return MOTIP(detr=_Detr(), detr_framework="rf_detr", only_detr=False, trajectory_modeling=_TM(), id_decoder=_Stub(),
                     detr_hidden_dim=32, temporal_adapter=ta)
    assert build(None).temporal_adapter is None
    m = build(dict(d_model=32, num_layers=2, gate_init=1.0)).eval()
    s = _seq()
    x0 = s["trajectory_features"].clone()
    out = m(seq_info=s, part="trajectory_modeling")
    assert not torch.allclose(out["seen"], x0) and any(n.startswith("temporal_adapter.") for n, _ in m.named_parameters())
    assert torch.equal(build(None)(seq_info=_seq(), part="trajectory_modeling")["seen"], x0)
