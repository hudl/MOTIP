# Track-anchored ("prior") queries for RF-DETR (2026-12-04, obsidian-vault/sessions/2026-11-27-mask-depth-losses.md Addenda 15-16).
#
# RF-DETR two-stage starts its decoder queries at the top-scored encoder proposals, each slot with its own learned content vector. Under
# heavy overlap the occluded player often gets no query that survives the decoder's duplicate suppression. Here the LAST K slots (the
# lowest-ranked proposals) start at prior boxes instead: in training, the frame's GT boxes jittered by about one frame of motion (plus
# drops, stale and false priors); at inference, the detector's own confident boxes of the previous frame. A prior slot takes the TOP
# slot's learned content plus a learned offset (`delta`, zero-init): phase 0 showed the low slots' own content scores ~0 wherever it
# starts, while the top slot's content found the occludee (occludee kept 77% -> 88%) at the cost of duplicates, which only training
# can remove (Hungarian matching makes prior and normal queries compete for each player). Query count, outputs and everything
# downstream (matching, ID decoder) are unchanged: a prior slot is an ordinary query that starts elsewhere.
#
# Boxes are normalised cxcywh in the frame the model outputs (= the DETR targets' frame). With RFDETR_BBOX_REPARAM the decoder's
# `refpoints_unsigmoid` are plain boxes, which is the only mode supported.
from __future__ import annotations

import torch
import torch.nn as nn


class PriorQueries(nn.Module):
    def __init__(self, dim: int, max_priors: int, infer_thresh: float = 0.5, infer_nms: float = 0.8):
        super().__init__()
        self.max_priors = int(max_priors)
        self.infer_thresh = float(infer_thresh)
        self.infer_nms = float(infer_nms)
        self.delta = nn.Parameter(torch.zeros(dim))
        self._boxes: torch.Tensor | None = None   # (N, K, 4)
        self._valid: torch.Tensor | None = None   # (N, K) bool

    def set(self, priors):
        """priors: None or (boxes (N, K, 4), valid (N, K)) for the N frames of the next forward."""
        if priors is None:
            self._boxes = self._valid = None
            return
        boxes, valid = priors
        assert boxes.dim() == 3 and boxes.shape[-1] == 4 and valid.shape == boxes.shape[:2], (boxes.shape, valid.shape)
        assert boxes.shape[1] <= self.max_priors, f"{boxes.shape[1]} priors > PRIOR_QUERIES_MAX {self.max_priors}"
        self._boxes, self._valid = boxes, valid.bool()

    def pre_hook(self, mod, args, kwargs):
        if self._boxes is None or self._boxes.shape[1] == 0:
            return None
        assert "refpoints_unsigmoid" in kwargs and len(args) >= 1, "unexpected RF-DETR decoder call signature"
        ref, tgt = kwargs["refpoints_unsigmoid"], args[0]
        n, q, _ = ref.shape
        k = self._boxes.shape[1]
        assert self._boxes.shape[0] == n, f"priors for {self._boxes.shape[0]} frames, decoder batch {n}"
        assert tgt.shape[:2] == (n, q) and k <= q
        v = self._valid.to(ref.device)[..., None]
        boxes = self._boxes.to(device=ref.device, dtype=ref.dtype)
        ref = torch.cat([ref[:, : q - k], torch.where(v, boxes, ref[:, q - k:])], dim=1)
        content = (tgt[:, :1] + self.delta.to(tgt.dtype)).expand(-1, k, -1)
        tgt = torch.cat([tgt[:, : q - k], torch.where(v, content, tgt[:, q - k:])], dim=1)
        kwargs["refpoints_unsigmoid"] = ref
        return (tgt,) + tuple(args[1:]), kwargs

    def attach(self, decoder: nn.Module):
        decoder.register_forward_pre_hook(self.pre_hook, with_kwargs=True)


def _cxcywh_clamp(b: torch.Tensor) -> torch.Tensor:
    x1y1 = (b[:, :2] - b[:, 2:] / 2).clamp(0, 1)
    x2y2 = (b[:, :2] + b[:, 2:] / 2).clamp(0, 1)
    wh = (x2y2 - x1y1).clamp(min=1e-3)
    return torch.cat([(x1y1 + x2y2) / 2, wh], dim=1)


def training_priors(annotations: list, k: int, *, p_none: float, p_drop: float, center_sigma: float, scale_sigma: float,
                    p_stale: float, n_false: float, generator: torch.Generator | None = None):
    """Prior boxes of every frame of the batch, as the detector would get them from its previous frame at inference.

    annotations[b][t]["bbox"]: (n, 4) normalised cxcywh GT, ["id"]: (n,). Per frame: with p_none no priors at all (first frame of a
    clip, re-entry); else each GT box is kept with 1 - p_drop and jittered (centre N(0, center_sigma * wh), size log-normal
    scale_sigma), each GT box of the previous window frame whose id has left this frame is added with p_stale (a track the player has
    left), and Poisson(n_false) false priors (a random GT box of the frame moved to a random place: a ghost / wrong detection) are
    added. Shuffled, capped at k. Returns boxes (B, T, k, 4), valid (B, T, k) on CPU.
    """
    g = generator
    B, T = len(annotations), len(annotations[0])
    boxes = torch.zeros(B, T, k, 4)
    valid = torch.zeros(B, T, k, dtype=torch.bool)

    def rand(*s):
        return torch.rand(*s, generator=g)

    for b in range(B):
        for t in range(T):
            if rand(1).item() < p_none:
                continue
            gt = annotations[b][t]["bbox"].detach().float().cpu().reshape(-1, 4)
            ids = annotations[b][t]["id"].detach().cpu().reshape(-1)
            if len(gt) == 0:
                continue
            parts = []
            keep = rand(len(gt)) >= p_drop
            if keep.any():
                p = gt[keep].clone()
                p[:, :2] += torch.randn(len(p), 2, generator=g) * center_sigma * p[:, 2:]
                p[:, 2:] *= torch.exp(torch.randn(len(p), 2, generator=g) * scale_sigma)
                parts.append(p)
            if t > 0 and p_stale > 0:
                pg = annotations[b][t - 1]["bbox"].detach().float().cpu().reshape(-1, 4)
                pid = annotations[b][t - 1]["id"].detach().cpu().reshape(-1)
                gone = ~torch.isin(pid, ids)
                gone &= rand(len(pid)) < p_stale
                if gone.any():
                    parts.append(pg[gone].clone())
            nf = int(torch.poisson(torch.tensor([float(n_false)]), generator=g).item()) if n_false > 0 else 0
            if nf > 0:
                f = gt[torch.randint(len(gt), (nf,), generator=g)].clone()
                f[:, :2] = rand(nf, 2)
                parts.append(f)
            if not parts:
                continue
            p = _cxcywh_clamp(torch.cat(parts, dim=0))
            p = p[torch.randperm(len(p), generator=g)][:k]
            boxes[b, t, : len(p)] = p
            valid[b, t, : len(p)] = True
    return boxes, valid


def inference_priors(detr_out: dict, num_classes: int | None, k: int, thresh: float, nms: float | None = 0.8):
    """The detector's own boxes of THIS frame scoring >= thresh (top k after NMS at IoU nms), as the next frame's priors: (1, k, 4), (1, k).

    NMS: training priors hold at most one box per player. Without it the duplicates a prior query adds come back as priors on the next
    frame and multiply (run A ep12 with priors, untrained: 9 -> 30 priors in 10 frames). IoU 0.8 keeps most overlapping pairs apart.
    """
    logits = detr_out["pred_logits"][0]
    scores = (logits[..., :num_classes] if num_classes is not None else logits).sigmoid().max(-1).values
    order = torch.where(scores >= thresh)[0]
    if nms is not None and len(order) > 1:
        from torchvision.ops import nms as _nms
        b = detr_out["pred_boxes"][0][order].float()
        xyxy = torch.cat([b[:, :2] - b[:, 2:] / 2, b[:, :2] + b[:, 2:] / 2], dim=1)
        order = order[_nms(xyxy, scores[order].float(), nms)]
    order = order[scores[order].argsort(descending=True)][:k]
    boxes = torch.zeros(1, k, 4, device=logits.device, dtype=detr_out["pred_boxes"].dtype)
    valid = torch.zeros(1, k, dtype=torch.bool, device=logits.device)
    boxes[0, : len(order)] = detr_out["pred_boxes"][0][order]
    valid[0, : len(order)] = True
    return boxes, valid
