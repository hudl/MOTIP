# IHC: inference-faithful token dropping for ID-decoder training (cfg AUG_DET_DROP, default off).
#
# Training builds every ID token from the detector query Hungarian-matched to a GT object, so every GT player has a token in every
# frame whatever the detector made of him. At inference a detection only exists if its score passes DET_THRESH and, to be the right
# player's box, it has to sit on him. At contacts the occluded player fails that in a large share of frames (2026-12-03,
# obsidian-vault/sessions/2026-11-27-mask-depth-losses.md Addenda 7-8: behind player at pair IoU > 0.5 usable in ~56% of frames; 77% of
# run A's persistent crossing swaps follow such a dropout), and the decoder never saw it in training.
#
# With AUG_DET_DROP the GT objects the detector "loses" in a frame -- matched query score (sigmoid of the max class logit over
# NUM_CLASSES, as RuntimeTracker._get_activate_detections) < AUG_DET_DROP_SCORE (default DET_THRESH) or IoU(matched pred box, GT box)
# < AUG_DET_DROP_IOU (0.5) -- have their trajectory AND unknown tokens masked in that frame (prepare_for_motip), and the unknown labels
# are re-derived with the transform's newborn rule (no visible trajectory token strictly before t -> newborn), so a player first seen
# after a lost stretch is a newborn exactly as at inference. Applied per window with probability AUG_DET_DROP_PROB (1.0).
# Nothing changes at inference.
#
# DD2 (AUG_DET_DROP_RATE, 2026-12-03, Addendum 11): the jointly trained detector scores its own training clips higher than unseen
# ones, and more so as training goes on (DD at a fixed 0.5: 4.9% lost in epoch 0, 3-5% in epoch 1, vs ~11% at inference on unseen
# clips). With a target rate the score threshold is adapted every step (DropRateController, all ranks in sync) so the lost fraction
# (score OR IoU criterion) tracks AUG_DET_DROP_RATE; who is lost is still decided by the score, i.e. the lowest-scoring players.
import torch

from utils.box_ops import box_cxcywh_to_xyxy


def paired_iou(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Element-wise IoU of two (N, 4) xyxy box sets (row i with row i)."""
    lt = torch.maximum(a[:, :2], b[:, :2])
    rb = torch.minimum(a[:, 2:], b[:, 2:])
    inter = (rb - lt).clamp(min=0).prod(-1)
    area = lambda x: (x[:, 2:] - x[:, :2]).clamp(min=0).prod(-1)  # noqa: E731
    return inter / (area(a) + area(b) - inter).clamp(min=1e-12)


def lost_gt_masks(detr_outputs: dict, detr_indices: list, annotations: list, num_classes: int | None, score_thresh: float,
                  iou_thresh: float, window_prob: float = 1.0) -> list:
    """-> one bool tensor per flattened (b, t) frame, indexed by GT annotation index: True = the inference detector would not
    give that object a usable detection here. Windows not selected (prob ``window_prob``) get all-False masks."""
    _B, _T = len(annotations), len(annotations[0])
    logits, boxes = detr_outputs["pred_logits"], detr_outputs["pred_boxes"]
    out = []
    for b in range(_B):
        use = window_prob >= 1.0 or bool(torch.rand(()) < window_prob)
        for t in range(_T):
            flat = b * _T + t
            n_gt = len(annotations[b][t]["bbox"])
            lost = torch.zeros(n_gt, dtype=torch.bool, device=logits.device)
            q_idx, gt_idx = detr_indices[flat]
            if use and len(q_idx) > 0:
                q_idx, gt_idx = q_idx.to(logits.device), gt_idx.to(logits.device)
                lg = logits[flat][q_idx].detach().float()
                lg = lg[..., :num_classes] if num_classes is not None else lg
                score = lg.sigmoid().max(dim=-1).values
                gt = annotations[b][t]["bbox"].to(logits.device)[gt_idx].float()
                iou = paired_iou(box_cxcywh_to_xyxy(boxes[flat][q_idx].detach().float()), box_cxcywh_to_xyxy(gt))
                lost[gt_idx] = (score < score_thresh) | (iou < iou_thresh)
            out.append(lost)
    return out


class DropRateController:
    """Online threshold for a target lost fraction: thresh += gain * (target - observed), clamped to [lo, hi]. ``observed`` is
    summed over ranks when torch.distributed is initialised, so every rank keeps the same threshold."""

    def __init__(self, target: float, init: float, gain: float = 0.05, lo: float = 0.05, hi: float = 0.99):
        assert 0.0 < target < 1.0 and lo < hi, (target, lo, hi)
        self.target, self.thresh, self.gain, self.lo, self.hi = float(target), float(init), float(gain), float(lo), float(hi)

    def update(self, n_lost: int, n_obj: int, device=None) -> float:
        """Feed this step's counts; returns the observed (global) fraction. The new threshold is used from the next step."""
        import torch.distributed as dist
        if dist.is_available() and dist.is_initialized():
            c = torch.tensor([float(n_lost), float(n_obj)], device=device)
            dist.all_reduce(c)
            n_lost, n_obj = c[0].item(), c[1].item()
        if n_obj <= 0:
            return 0.0
        obs = n_lost / n_obj
        self.thresh = min(self.hi, max(self.lo, self.thresh + self.gain * (self.target - obs)))
        return obs


def drop_slots(slot_masks: torch.Tensor, slot_ann_idxs: torch.Tensor, lost: torch.Tensor) -> torch.Tensor:
    """(N,) masks / ann idxs of one (group, frame) side + the frame's ``lost`` -> new masks (visible slots built from a lost object
    become masked). Masked slots (ann idx may be -1) are left as they are."""
    if lost.numel() == 0:
        return slot_masks
    idx = slot_ann_idxs.clamp(min=0, max=lost.numel() - 1).to(lost.device)
    return slot_masks | (~slot_masks & lost[idx].to(slot_masks.device))


def relabel_newborn(trajectory_masks: torch.Tensor, unknown_id_labels: torch.Tensor, num_id_vocabulary: int) -> torch.Tensor:
    """(B, G, T, N): an unknown slot with no visible trajectory token at any earlier frame of its (b, g, n) is a newborn (label =
    ``num_id_vocabulary``), the rule data/transforms.TurnIntoTrajectoryAndUnknown applies. Returns new labels (input untouched)."""
    born = torch.cumsum((~trajectory_masks).int(), dim=2) > 0
    born_before = torch.cat([torch.zeros_like(born[:, :, :1]), born[:, :, :-1]], dim=2)
    labels = unknown_id_labels.clone()
    labels[~born_before] = num_id_vocabulary
    return labels
