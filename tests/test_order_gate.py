"""Tests for the depth-order gate (models/order_gate.py + RuntimeTracker._apply_order_gate). Same stub setup as
test_rink_gate.py; boxes are cxcywh normalised on a 1000 x 1000 canvas."""
import torch

from models.order_gate import order_scores, order_penalty
from test_rink_gate import _tracker, _labels, K
from utils.misc import distributed_device


def px(*boxes):
    return torch.tensor(boxes, dtype=torch.float32) * 1000.0


def test_lower_feet_is_nearer_and_symmetric():
    s, n, c = order_scores(px([0.50, 0.48, 0.05, 0.10], [0.51, 0.52, 0.05, 0.10]))
    assert s[1] > 0.9 and s[0] < -0.9 and n.tolist() == [1, 1] and c.tolist() == [True, True]
    assert abs(float(s[0] + s[1])) < 1e-6


def test_tie_is_near_zero_and_far_boxes_have_no_neighbours():
    s, _, _ = order_scores(px([0.50, 0.50, 0.05, 0.10], [0.51, 0.502, 0.05, 0.10]))
    assert abs(float(s[0])) < 0.2 and abs(float(s[1])) < 0.2
    s, n, c = order_scores(px([0.1, 0.5, 0.05, 0.10], [0.9, 0.5, 0.05, 0.10]))
    assert s.tolist() == [0.0, 0.0] and n.tolist() == [0, 0] and c.tolist() == [False, False]


def test_neighbours_without_overlap_are_not_in_contact():
    # 1.2 heights apart in x, no box overlap: neighbours (radius 2) but not in contact.
    s, n, c = order_scores(px([0.30, 0.48, 0.05, 0.10], [0.42, 0.52, 0.05, 0.10]))
    assert n.tolist() == [1, 1] and c.tolist() == [False, False] and float(s[1]) > 0.9


def test_penalty_only_for_opposing_order_in_contact():
    s = torch.tensor([-1.0, 1.0])
    mem = torch.tensor([1.0, -1.0, 0.0])
    p = order_penalty(s, torch.tensor([True, True]), mem, margin=0.1)
    assert torch.allclose(p, torch.tensor([[0.9, 0.0, 0.0], [0.0, 0.9, 0.0]]))
    p0 = order_penalty(s, torch.tensor([False, True]), mem, margin=0.1)
    assert float(p0[0].sum()) == 0.0 and float(p0[1].sum()) > 0.0


def _two_tracks(**kw):
    hist = [[[0.50, 0.48, 0.05, 0.10], [0.51, 0.52, 0.05, 0.10]]]
    return _tracker(hist, [3, 4], rink_gate=False, **kw)


DETS = [[0.50, 0.48, 0.05, 0.10], [0.51, 0.52, 0.05, 0.10]]     # det 0 farther, det 1 nearer, overlapping
ROWS = [{3: 0.50, 4: 0.45}, {3: 0.45, 4: 0.50}]                  # the model prefers the "wrong" pairing slightly


def test_off_by_default_keeps_model_assignment():
    tr = _two_tracks()
    assert tr.order_gate is False
    tr._track_order = {3: 1.0, 4: -1.0}
    assert _labels(tr, ROWS, DETS) == [3, 4]


def test_gate_overrides_a_close_call_towards_the_remembered_order():
    # Track 3 was the nearer one, track 4 the farther one. Det 1 is now the nearer: it must take 3, det 0 takes 4.
    tr = _two_tracks(order_gate=True, order_gate_lambda=1.0)
    tr._track_order = {3: 1.0, 4: -1.0}
    assert _labels(tr, ROWS, DETS) == [4, 3]
    assert tr.order_stats["penalised_pairs"] >= 2


def test_gate_needs_a_remembered_order():
    tr = _two_tracks(order_gate=True, order_gate_lambda=1.0)
    assert _labels(tr, ROWS, DETS) == [3, 4]                     # no memory -> no effect


def test_memory_is_frozen_in_contact_and_set_when_apart():
    dev = distributed_device()
    tr = _two_tracks(order_gate=True)
    tr._track_order = {3: 1.0, 4: -1.0}
    # contact frame (the two boxes overlap): the memory must not change, even though the current order is reversed
    tr._remember_order(boxes=torch.tensor(DETS, device=dev), id_labels=torch.tensor([3, 4], device=dev))
    assert tr._track_order == {3: 1.0, 4: -1.0}
    # neighbours that do not overlap: memory is written (det 0 is the farther one -> label 3 is remembered as farther)
    apart = [[0.30, 0.48, 0.05, 0.10], [0.42, 0.52, 0.05, 0.10]]
    tr._remember_order(boxes=torch.tensor(apart, device=dev), id_labels=torch.tensor([3, 4], device=dev))
    assert tr._track_order[3] < -0.9 and tr._track_order[4] > 0.9
    # a newborn label (== vocabulary size) is never remembered
    tr._remember_order(boxes=torch.tensor(apart, device=dev), id_labels=torch.tensor([K, 4], device=dev))
    assert K not in tr._track_order
