"""Tests for AUG_DET_DROP (models/motip/det_drop.py + train.prepare_for_motip): inference-faithful token dropping."""
import copy

import torch

from data.transforms import TurnIntoTrajectoryAndUnknown
from models.motip.det_drop import drop_slots, lost_gt_masks, paired_iou, relabel_newborn

V = 50          # ID vocabulary; label V = newborn


def _logit(p):
    return torch.log(torch.tensor(p) / (1 - torch.tensor(p)))


def _outputs(scores, boxes, n_classes=3, Q=6, D=4):
    """Per frame: query q < len(scores[t]) has class-0 probability scores[t][q] and box boxes[t][q]; every other logit -10.
    An extra (background) channel after n_classes is set high: it must be ignored (RF-DETR's num_classes + 1 logits)."""
    T = len(scores)
    logits = torch.full((T, Q, n_classes + 1), -10.0)
    logits[..., n_classes] = 10.0
    pb = torch.full((T, Q, 4), 0.5)
    for t in range(T):
        for q, (s, b) in enumerate(zip(scores[t], boxes[t])):
            logits[t, q, 0] = _logit(s)
            pb[t, q] = torch.tensor(b)
    return {"pred_logits": logits, "pred_boxes": pb, "outputs": torch.randn(T, Q, D)}


def test_paired_iou():
    a = torch.tensor([[0.0, 0.0, 1.0, 1.0], [0.0, 0.0, 1.0, 1.0]])
    b = torch.tensor([[0.0, 0.0, 1.0, 1.0], [0.5, 0.0, 1.5, 1.0]])
    assert torch.allclose(paired_iou(a, b), torch.tensor([1.0, 1 / 3]))


def _clip_annotations(T, gt_boxes):
    """One window (B = 1, G = 1) through the real TurnIntoTrajectoryAndUnknown (no occlusion / switch aug)."""
    N = len(gt_boxes)
    raw = []
    for t in range(T):
        raw.append({"bbox": torch.tensor(gt_boxes, dtype=torch.float32),
                    "id_labels": torch.arange(N)[None, None, :], "id_masks": torch.zeros((1, 1, N), dtype=torch.bool),
                    "ann_idxs": torch.arange(N)[None, None, :], "times": torch.full((1, 1, N), t, dtype=torch.int64)})
    tr = TurnIntoTrajectoryAndUnknown(num_id_vocabulary=V, aug_trajectory_occlusion_prob=0.0, aug_trajectory_switch_prob=0.0)
    _, ann, _ = tr([None] * T, raw, None)
    return [ann]


GT = [[0.2, 0.5, 0.1, 0.2], [0.6, 0.5, 0.1, 0.2]]


def test_lost_gt_masks_score_iou_classes_and_window_prob():
    ann = _clip_annotations(2, GT)
    off_box = [0.68, 0.5, 0.1, 0.2]          # IoU with GT 1 ~ 0.11
    out = _outputs(scores=[[0.9, 0.2], [0.9, 0.9]], boxes=[[GT[0], GT[1]], [GT[0], off_box]])
    # frame 0: GT 1 matched to query 1 (score 0.2 < 0.3); frame 1: GT 1 matched to query 1 (box off); GT 0 always fine.
    idx = [(torch.tensor([0, 1]), torch.tensor([0, 1])), (torch.tensor([1, 0]), torch.tensor([1, 0]))]
    lost = lost_gt_masks(out, idx, ann, num_classes=3, score_thresh=0.3, iou_thresh=0.5)
    assert lost[0].tolist() == [False, True] and lost[1].tolist() == [False, True]
    # thresholds really bite: 0.1 keeps the score-0.2 one, IoU 0.1 keeps the offset box
    lost = lost_gt_masks(out, idx, ann, num_classes=3, score_thresh=0.1, iou_thresh=0.1)
    assert lost[0].tolist() == [False, False] and lost[1].tolist() == [False, False]
    # the background channel would make every score ~1 if it were not sliced off: nothing lost then for score reasons
    lost = lost_gt_masks(out, idx, ann, num_classes=None, score_thresh=0.3, iou_thresh=0.0)
    assert lost[0].tolist() == [False, False]
    # window not selected -> nothing lost
    lost = lost_gt_masks(out, idx, ann, num_classes=3, score_thresh=0.3, iou_thresh=0.5, window_prob=0.0)
    assert not any(x.any() for x in lost)


def test_drop_slots_only_visible_and_safe_for_masked_slots():
    masks = torch.tensor([False, False, True])
    ann_idxs = torch.tensor([1, 0, -1])
    out = drop_slots(masks, ann_idxs, torch.tensor([True, False]))
    assert out.tolist() == [False, True, True]     # slot 0 is built from object 1 (kept), slot 1 from object 0 (lost)
    assert masks.tolist() == [False, False, True]      # input untouched


def test_relabel_newborn_rule():
    # (B=1, G=1, T=4, N=2): slot 0 visible everywhere; slot 1 masked at t 0-1, visible at t 2-3.
    tm = torch.tensor([[[[False, True], [False, True], [False, False], [False, False]]]])
    labels = torch.tensor([[[[0, 1], [0, 1], [0, 1], [0, 1]]]])
    out = relabel_newborn(tm, labels, V)
    assert out[0, 0, :, 0].tolist() == [V, 0, 0, 0]       # first frame always newborn (as the transform)
    assert out[0, 0, :, 1].tolist() == [V, V, V, 1]       # newborn until a visible token exists strictly before t


def _prep(ann, out, idx, lost=None):
    from train import prepare_for_motip
    return prepare_for_motip(out, copy.deepcopy(ann), idx, lost=lost, num_id_vocabulary=V if lost is not None else None)


def test_prepare_for_motip_drop_is_identity_when_nothing_is_lost():
    T = 4
    ann = _clip_annotations(T, GT)
    out = _outputs(scores=[[0.9, 0.9]] * T, boxes=[[GT[0], GT[1]]] * T)
    idx = [(torch.tensor([0, 1]), torch.tensor([0, 1]))] * T
    base = _prep(ann, out, idx)
    lost = lost_gt_masks(out, idx, ann, num_classes=3, score_thresh=0.3, iou_thresh=0.5)
    on = _prep(ann, out, idx, lost=lost)
    for k in base:
        assert torch.equal(base[k], on[k]), k


def test_prepare_for_motip_masks_lost_player_and_relabels_newborn():
    T = 4
    ann = _clip_annotations(T, GT)
    # GT 1 is lost (score 0.1) at frames 0 and 1, fine at 2 and 3; GT 0 fine throughout.
    out = _outputs(scores=[[0.9, 0.1], [0.9, 0.1], [0.9, 0.9], [0.9, 0.9]], boxes=[[GT[0], GT[1]]] * T)
    idx = [(torch.tensor([0, 1]), torch.tensor([0, 1]))] * T
    base = _prep(ann, out, idx)
    lost = lost_gt_masks(out, idx, ann, num_classes=3, score_thresh=0.3, iou_thresh=0.5)
    on = _prep(ann, out, idx, lost=lost)
    # player 0 untouched
    for k in ("trajectory_masks", "unknown_masks", "unknown_id_labels"):
        assert torch.equal(base[k][..., 0], on[k][..., 0]), k
    # player 1: no tokens at t 0-1, tokens again at t 2-3
    assert on["trajectory_masks"][0, 0, :, 1].tolist() == [True, True, False, False]
    assert on["unknown_masks"][0, 0, :, 1].tolist() == [True, True, False, False]
    # baseline labels: newborn at t 0, his ID after; with the drop he is first seen at t 2 -> newborn there, ID at t 3
    assert base["unknown_id_labels"][0, 0, :, 1].tolist() == [V, 1, 1, 1]
    assert on["unknown_id_labels"][0, 0, 2:, 1].tolist() == [V, 1]
    # the features of his visible tokens are still his own detection's
    assert torch.equal(on["unknown_features"][0, 0, 2:, 1], base["unknown_features"][0, 0, 2:, 1])


# ------------------------------------------------------------------------------------------------ DD2: target-rate controller
def test_rate_controller_converges_to_the_target_on_a_score_distribution():
    from models.motip.det_drop import DropRateController
    g = torch.Generator().manual_seed(0)
    # scores as on training clips: most players near 1, a tail of low ones; IoU-lost players (always lost) 2%
    c = DropRateController(target=0.11, init=0.5, gain=0.05)
    for _ in range(2000):
        s = torch.cat([torch.rand(180, generator=g) * 0.1 + 0.9, torch.rand(20, generator=g)])
        iou_lost = torch.rand(200, generator=g) < 0.02
        lost = (s < c.thresh) | iou_lost
        c.update(int(lost.sum()), lost.numel())
    fr = []
    for _ in range(500):
        s = torch.cat([torch.rand(180, generator=g) * 0.1 + 0.9, torch.rand(20, generator=g)])
        lost = (s < c.thresh) | (torch.rand(200, generator=g) < 0.02)
        fr.append(lost.float().mean().item())
        c.update(int(lost.sum()), lost.numel())
    assert abs(sum(fr) / len(fr) - 0.11) < 0.01, sum(fr) / len(fr)
    assert 0.5 < c.thresh < 0.99


def test_rate_controller_clamps_and_ignores_empty_steps():
    from models.motip.det_drop import DropRateController
    c = DropRateController(target=0.5, init=0.9, gain=1.0, lo=0.1, hi=0.95)
    c.update(0, 10)                     # observed 0 -> +0.5, clamped at hi
    assert c.thresh == 0.95
    for _ in range(5):
        c.update(10, 10)                # observed 1 -> -0.5 each, clamped at lo
    assert c.thresh == 0.1
    assert c.update(0, 0) == 0.0 and c.thresh == 0.1
