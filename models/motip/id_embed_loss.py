# IHC: hard-negative identity loss on the RF-DETR output embeddings the MOTIP ID decoder consumes (cfg ID_EMBED_LOSS,
# default off: no head, no parameters, no loss). A small projection head maps each GT-matched query's embedding to a
# unit vector; a supervised-contrastive (InfoNCE) term over every GT-matched query of a training window pulls the same
# GT identity in other frames together and pushes the other identities apart, with the negatives that overlap or nearly
# overlap the anchor (box IoU > hard_iou, or feet closer than hard_rink_m metres on the rink) within hard_frames sampled
# steps up-weighted by hard_weight. The loss reaches the detector through the frames that run with gradients
# (DETR_NUM_TRAIN_FRAMES); the head keeps the raw embedding free of a metric-space constraint.
# Optional, off: an auxiliary GT-team term on the same projected embeddings (same team positive, other team negative;
# training-only labels from a per-sequence gt/gt_team.txt sidecar, nothing at inference).
# See obsidian-vault/sessions/2026-11-21-joint-ablation-rink-idloss.md.
#
# ID_EMBED_MODE: fdta = FDTA's Identity Adapter (github.com/Spongebobbbbbbbb/FDTA, SetCriterion.loss_Identity_Adapter): only matched queries whose GIoU with
# their GT box is >= ID_EMBED_GIOU_MIN (0.5) take part; a positive pair (same GT id, any two frames of the window) weighs the harmonic mean of the two GIoUs;
# for each positive (i, j) the denominator holds j and all negatives of i (the other positives are left out); value = tau * sum / n_anchors; skipped before
# ID_EMBED_MIN_EPOCH; head = 3-layer ReLU MLP. No hard-negative up-weighting. Default 'ours' = the loss below.
#
# Mask / depth extensions (training-only labels from <VIS_SIDECAR_DIR>/<split>/<seq>/gt_vis.txt; nothing at inference):
#  - ID_EMBED_QUALITY (quality-aware weighting, after FDTA's identity adapter): contam_i = share of player i's GT box covered by
#    other players' SAM masks. A positive pair weighs (1 - Qp*contam_i)(1 - Qp*contam_p) (a contaminated view is a noisy positive);
#    a hard negative weighs x(1 + Qn*max(contam_i, contam_n)) (the pairs the decoder swaps are pushed apart harder).
#  - ORDER_LOSS (training-time depth supervision, after FDTA's spatial adapter, reduced to a rank): a scalar 'nearness' read from
#    the same embedding, trained with a pairwise logistic loss on overlapping same-frame pairs whose exclusive-mask VDA depth
#    differs by more than ORDER_GAP (both masks confident). Dropped at inference.

import torch
import torch.nn as nn
import torch.nn.functional as F


class IDEmbedHead(nn.Module):
    """Linear -> GELU -> Linear -> L2 normalise."""

    def __init__(self, in_dim: int = 256, hidden: int = 256, out_dim: int = 128, order: bool = False, mlp3: bool = False):
        super().__init__()
        self.net = (nn.Sequential(nn.Linear(in_dim, hidden), nn.ReLU(), nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, out_dim)) if mlp3
                    else nn.Sequential(nn.Linear(in_dim, hidden), nn.GELU(), nn.Linear(hidden, out_dim)))
        # ORDER_LOSS: a scalar nearness read from the same embedding, returned as one extra column after the unit vector
        self.order = nn.Sequential(nn.Linear(in_dim, hidden), nn.GELU(), nn.Linear(hidden, 1)) if order else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.to(self.net[0].weight.dtype)
        z = F.normalize(self.net(x).float(), dim=-1)
        if self.order is None:
            return z
        return torch.cat([z, self.order(x).float()], dim=-1)


def _box_iou_cxcywh(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """(M, 4) x (M', 4) normalised cxcywh -> (M, M') IoU."""
    def xyxy(x):
        return torch.cat([x[:, :2] - x[:, 2:] / 2, x[:, :2] + x[:, 2:] / 2], dim=-1)
    a, b = xyxy(a.float()), xyxy(b.float())
    lt = torch.maximum(a[:, None, :2], b[None, :, :2])
    rb = torch.minimum(a[:, None, 2:], b[None, :, 2:])
    inter = (rb - lt).clamp(min=0).prod(-1)
    area_a = (a[:, 2:] - a[:, :2]).clamp(min=0).prod(-1)
    area_b = (b[:, 2:] - b[:, :2]).clamp(min=0).prod(-1)
    return inter / (area_a[:, None] + area_b[None, :] - inter).clamp(min=1e-8)


def hard_negative_mask(ids, frames, boxes, rink_xy=None, hard_iou: float = 0.1, hard_rink_m: float = 1.5,
                       hard_frames: int = 1) -> torch.Tensor:
    """(M, M) bool: pairs of different identities whose GT boxes overlap (IoU > hard_iou) or whose feet are closer than
    hard_rink_m metres (when ``rink_xy`` is given and both are finite), at sampled steps at most ``hard_frames`` apart."""
    diff_id = ids[:, None] != ids[None, :]
    near_t = (frames[:, None] - frames[None, :]).abs() <= hard_frames
    near = _box_iou_cxcywh(boxes, boxes) > hard_iou
    if rink_xy is not None and hard_rink_m > 0:
        xy = rink_xy.float()
        ok = torch.isfinite(xy).all(-1)
        d = (torch.nan_to_num(xy)[:, None] - torch.nan_to_num(xy)[None]).norm(dim=-1)
        near = near | (ok[:, None] & ok[None, :] & (d < hard_rink_m))
    return diff_id & near_t & near


def supcon_weighted(z: torch.Tensor, pos: torch.Tensor, neg_weight: torch.Tensor, temp: float, pos_weight=None):
    """Supervised contrastive loss with per-pair negative weights.

    z (M, D) unit vectors; pos (M, M) bool positives (diagonal ignored); neg_weight (M, M) >= 0 weight of each pair in
    the denominator when it is a negative (positives count 1). Loss of anchor i = -mean_{p in P(i)} log(e^{s_ip} /
    (sum_{p'} e^{s_ip'} + sum_n w_in e^{s_in})); averaged over anchors with at least one positive.
    Returns (loss, n_anchors). A window with no positive pair gives (z.sum() * 0, 0) so the graph stays connected."""
    M = z.shape[0]
    eye = torch.eye(M, dtype=torch.bool, device=z.device)
    pos = pos & ~eye
    has = pos.any(1)
    if M < 2 or not has.any():
        return z.sum() * 0.0, 0
    s = (z @ z.t()) / temp
    w = torch.where(pos, torch.ones_like(neg_weight), neg_weight).masked_fill(eye, 0.0)
    log_w = torch.where(w > 0, w.clamp(min=1e-12).log(), torch.full_like(w, float("-inf")))
    log_den = torch.logsumexp(s + log_w, dim=1)                                # (M,)
    lp = (s - log_den[:, None]).masked_fill(~pos, 0.0)
    if pos_weight is None:
        per = -(lp.sum(1) / pos.sum(1).clamp(min=1))
    else:    # quality-weighted mean over the positives of each anchor
        pw = torch.where(pos, pos_weight, torch.zeros_like(pos_weight))
        per = -((lp * pw).sum(1) / pw.sum(1).clamp(min=1e-6))
    return per[has].mean(), int(has.sum())


def window_id_embed_loss(z, ids, frames, boxes, rink_xy=None, temp: float = 0.1, hard_weight: float = 4.0,
                         hard_iou: float = 0.1, hard_rink_m: float = 1.5, hard_frames: int = 1, teams=None,
                         team_temp: float = 0.2, contam=None, quality_pos: float = 0.0, quality_neg: float = 0.0):
    """Loss terms and stats of one training window. ``z`` (M, D) projected unit vectors of the GT-matched queries,
    ``ids`` (M,) GT identity, ``frames`` (M,) sampled-step index, ``boxes`` (M, 4) GT cxcywh, ``rink_xy`` (M, 2) metres
    or None, ``teams`` (M,) int (-1 unknown) or None (no team term)."""
    hard = hard_negative_mask(ids, frames, boxes, rink_xy, hard_iou, hard_rink_m, hard_frames)
    pos = (ids[:, None] == ids[None, :])
    neg_w = torch.ones(hard.shape, dtype=z.dtype, device=z.device) + (float(hard_weight) - 1.0) * hard.to(z.dtype)
    pos_w = None
    if contam is not None and (quality_pos > 0 or quality_neg > 0):
        c = contam.to(z.dtype).clamp(0, 1)
        neg_w = 1.0 + (neg_w - 1.0) * (1.0 + quality_neg * torch.maximum(c[:, None], c[None, :]))
        pos_w = (1.0 - quality_pos * c)[:, None] * (1.0 - quality_pos * c)[None, :]
    loss, n_anchor = supcon_weighted(z, pos, neg_w, temp, pos_w)
    with torch.no_grad():
        s = z @ z.t()
        eye = torch.eye(len(ids), dtype=torch.bool, device=z.device)
        pos_ = pos & ~eye
        stats = {
            "n_anchor": n_anchor, "n_tokens": int(len(ids)), "n_hard": int(hard.sum()) // 2,
            "pos_sim": float(s[pos_].mean()) if pos_.any() else float("nan"),
            "neg_sim": float(s[~pos].mean()) if (~pos).any() else float("nan"),
            "hard_sim": float(s[hard].mean()) if hard.any() else float("nan"),
        }
    out = {"id_embed": loss}
    if teams is not None:
        known = teams >= 0
        tpos = known[:, None] & known[None, :] & (teams[:, None] == teams[None, :])
        tneg = known[:, None] & known[None, :] & (teams[:, None] != teams[None, :])
        # an anchor counts only when its window has both teams (otherwise there is no negative to separate from)
        tpos = tpos & tneg.any(1, keepdim=True)
        team_loss, n_t = supcon_weighted(z, tpos, tneg.to(z.dtype), team_temp)
        out["id_embed_team"] = team_loss
        stats["n_team_anchor"] = n_t
    return out, stats


def window_order_loss(s, frames, boxes, depth, conf, gap: float = 10.0, min_conf: float = 0.5, min_iou: float = 0.1):
    """Pairwise logistic rank loss on the nearness scalars ``s`` (M,): for same-frame pairs of different players with
    overlapping GT boxes (IoU > min_iou), both masks confident (conf >= min_conf) and exclusive-mask depths further apart
    than ``gap``, the larger-depth (nearer) player must score higher. Returns (loss, n_pairs, n_correct); a window without a
    pair gives a zero that keeps the graph connected."""
    ok = torch.isfinite(depth) & (conf >= min_conf)
    d = torch.nan_to_num(depth)
    same = frames[:, None] == frames[None, :]
    near = (d[:, None] - d[None, :]) > gap          # i is nearer than j
    pair = same & near & ok[:, None] & ok[None, :] & (_box_iou_cxcywh(boxes, boxes) > min_iou)
    if not pair.any():
        return s.sum() * 0.0, 0, 0
    diff = s[:, None] - s[None, :]
    loss = F.softplus(-diff[pair]).mean()
    return loss, int(pair.sum()), int((diff[pair] > 0).sum())


def giou_cxcywh_pair(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Element-wise generalized IoU of two (M, 4) normalised cxcywh box sets -> (M,)."""
    def xyxy(x):
        return torch.cat([x[:, :2] - x[:, 2:] / 2, x[:, :2] + x[:, 2:] / 2], dim=-1)
    a, b = xyxy(a.float()), xyxy(b.float())
    lt, rb = torch.maximum(a[:, :2], b[:, :2]), torch.minimum(a[:, 2:], b[:, 2:])
    inter = (rb - lt).clamp(min=0).prod(-1)
    union = (a[:, 2:] - a[:, :2]).clamp(min=0).prod(-1) + (b[:, 2:] - b[:, :2]).clamp(min=0).prod(-1) - inter
    enc = (torch.maximum(a[:, 2:], b[:, 2:]) - torch.minimum(a[:, :2], b[:, :2])).clamp(min=0).prod(-1)
    return inter / union.clamp(min=1e-8) - (enc - union) / enc.clamp(min=1e-8)


def fdta_contrastive(z, ids, giou, tau: float = 0.1, giou_min: float = 0.5, contam=None, quality_pos: float = 0.0):
    """FDTA's Identity Adapter loss on one window. ``z`` (M, D) projected embeddings of the matched queries, ``ids`` (M,) GT identity, ``giou`` (M,)
    GIoU of each matched query's box with its GT box. Returns (loss, n_anchor, stats). A window with no positive pair gives a connected zero."""
    keep = giou >= giou_min
    c = contam[keep].to(z.dtype).clamp(0, 1) if (contam is not None and quality_pos > 0) else None
    z, ids, giou = z[keep], ids[keep], giou[keep].clamp(min=1e-6)
    M = len(ids)
    stats = {"n_anchor": 0, "n_tokens": int(M), "n_hard": 0, "pos_sim": float("nan"), "neg_sim": float("nan"), "hard_sim": float("nan")}
    eye = torch.eye(M, dtype=torch.bool, device=z.device)
    pos = (ids[:, None] == ids[None, :]) & ~eye
    has = pos.any(1)
    if M < 2 or not has.any():
        return z.sum() * 0.0, 0, stats
    zn = F.normalize(z.float(), dim=-1)
    sim = zn @ zn.t()
    S = sim / tau
    neg = ~pos & ~eye
    neg_lse = torch.logsumexp(S.masked_fill(~neg, -1e4), dim=1)                           # (M,) over each anchor's negatives
    term = -(S - torch.logaddexp(S, neg_lse[:, None]))                                       # -log( e^S_ij / (e^S_ij + sum_neg e^S_ik) )
    w = 2.0 * giou[:, None] * giou[None, :] / (giou[:, None] + giou[None, :])               # harmonic mean of the two GIoUs
    if c is not None:    # mask-contamination weights of the pair (C3's positive weighting: (1 - qp*c_i)(1 - qp*c_j)) on top of the GIoU weight
        w = w * ((1.0 - quality_pos * c)[:, None] * (1.0 - quality_pos * c)[None, :])
    per_anchor = torch.where(pos, term * w, torch.zeros_like(term)).sum(1) / pos.sum(1).clamp(min=1)
    n_anchor = int(has.sum())
    loss = tau * per_anchor.sum() / max(1, n_anchor)
    with torch.no_grad():
        stats.update(n_anchor=n_anchor, pos_sim=float(sim[pos].mean()), neg_sim=float(sim[neg].mean()) if neg.any() else float("nan"))
    return loss, n_anchor, stats


def gather_matched(detr_outputs, detr_indices, annotations, rink=None, metas=None, with_giou: bool = False):
    """Per window b: the matched queries' (pre-head) embeddings (M_b, C), GT ids, sampled-step index, GT boxes, feet xy
    (when ``rink`` from train.rink_batch_from_metas is given; projected from the GT box) and GT team (from
    ``metas[b][t]['gt_team']`` {id: team} when present, else None)."""
    _B, _T = len(annotations), len(annotations[0])
    embeds = detr_outputs["outputs"]
    dev = embeds.device
    out = []
    for b in range(_B):
        e, i, f, bx, tm, pb = [], [], [], [], [], []
        any_team = metas is not None and any("gt_team" in m for m in metas[b])
        any_vis = metas is not None and any("gt_vis" in m for m in metas[b])
        vs = []
        for t in range(_T):
            flat = b * _T + t
            q_idx, gt_idx = detr_indices[flat]
            if len(q_idx) == 0:
                continue
            q_idx, gt_idx = q_idx.to(dev), gt_idx.to(dev)
            e.append(embeds[flat][q_idx])
            ids_t = annotations[b][t]["id"].to(dev)[gt_idx]
            i.append(ids_t)
            f.append(torch.full((len(q_idx),), t, dtype=torch.int64, device=dev))
            bx.append(annotations[b][t]["bbox"].to(dev)[gt_idx])
            if with_giou:
                pb.append(detr_outputs["pred_boxes"][flat][q_idx])
            if any_team:
                tmap = metas[b][t].get("gt_team", {})
                tm.append(torch.tensor([int(tmap.get(int(x), -1)) for x in ids_t.tolist()], dtype=torch.int64, device=dev))
            if any_vis:
                vmap = metas[b][t].get("gt_vis", {})
                vs.append(torch.tensor([vmap.get(int(x), (0.0, float("nan"), 0.0)) for x in ids_t.tolist()], dtype=torch.float32, device=dev))
        if not e:
            out.append(None)
            continue
        rec = {"embeds": torch.cat(e), "ids": torch.cat(i), "frames": torch.cat(f), "boxes": torch.cat(bx),
               "rink_xy": None, "teams": torch.cat(tm) if any_team else None,
               "vis": torch.cat(vs) if any_vis else None}      # (M, 3): contam, depth, conf
        rec["giou"] = giou_cxcywh_pair(torch.cat(pb), rec["boxes"]) if with_giou else None
        if rink is not None:
            from models.motip.rink_anchor import project_feet
            H = rink["H"][b].to(dev)[rec["frames"]]
            rec["rink_xy"] = project_feet(rec["boxes"], H, rink["flip"][b].to(dev)[rec["frames"]],
                                          rink["bounds"][b].to(dev)[rec["frames"]])
        out.append(rec)
    return out


class IDEmbedCriterion:
    """Config-driven wrapper: ``__call__(head, detr_outputs, detr_indices, annotations, rink, metas)`` -> (dict of
    weighted loss terms, dict of stats)."""

    def __init__(self, config: dict):
        self.weight = float(config.get("ID_EMBED_LOSS_WEIGHT", 0.1))
        self.temp = float(config.get("ID_EMBED_TEMP", 0.1))
        self.hard_weight = float(config.get("ID_EMBED_HARD_WEIGHT", 4.0))
        self.hard_iou = float(config.get("ID_EMBED_HARD_IOU", 0.1))
        self.hard_rink_m = float(config.get("ID_EMBED_HARD_RINK_M", 1.5))
        self.hard_frames = int(config.get("ID_EMBED_HARD_FRAMES", 1))
        self.team = bool(config.get("ID_EMBED_TEAM", False))
        self.team_weight = float(config.get("ID_EMBED_TEAM_WEIGHT", 0.05))
        self.team_temp = float(config.get("ID_EMBED_TEAM_TEMP", 0.2))
        self.mode = str(config.get("ID_EMBED_MODE", "ours"))
        assert self.mode in ("ours", "fdta"), self.mode
        self.giou_min = float(config.get("ID_EMBED_GIOU_MIN", 0.5))
        self.min_epoch = int(config.get("ID_EMBED_MIN_EPOCH", 0))
        self.epoch = 0                                   # set by train.py at the start of every epoch
        self.quality = bool(config.get("ID_EMBED_QUALITY", False))
        self.quality_pos = float(config.get("ID_EMBED_QUALITY_POS", 0.5))
        self.quality_neg = float(config.get("ID_EMBED_QUALITY_NEG", 1.0))
        self.order = bool(config.get("ORDER_LOSS", False))
        self.order_weight = float(config.get("ORDER_LOSS_WEIGHT", 0.05))
        self.order_gap = float(config.get("ORDER_GAP", 10.0))
        self.order_conf = float(config.get("ORDER_MIN_CONF", 0.5))
        self.order_iou = float(config.get("ORDER_MIN_IOU", 0.1))

    def gather(self, detr_outputs, detr_indices, annotations, rink=None, metas=None):
        """-> (records per window, (M_total, C) concatenation of their pre-head embeddings for one head call)."""
        recs = gather_matched(detr_outputs, detr_indices, annotations, rink=rink,
                              metas=metas if (self.team or self.quality or self.order) else None, with_giou=self.mode == "fdta")
        embeds = [r["embeds"] for r in recs if r is not None]
        flat = torch.cat(embeds) if embeds else detr_outputs["outputs"][:1, :0].reshape(0, detr_outputs["outputs"].shape[-1])
        return recs, flat

    def __call__(self, head, detr_outputs, detr_indices, annotations, rink=None, metas=None):
        recs, flat = self.gather(detr_outputs, detr_indices, annotations, rink=rink, metas=metas)
        return self.loss(recs, head(flat), detr_outputs["outputs"].device)

    def _fdta(self, z, rec):
        if self.epoch < self.min_epoch:        # FDTA: no identity loss in epoch 0 (warm-up)
            return {"id_embed": z.sum() * 0.0}, {"n_anchor": 0, "n_tokens": int(len(z)), "n_hard": 0, "pos_sim": float("nan"),
                                                "neg_sim": float("nan"), "hard_sim": float("nan")}
        contam = rec["vis"][:, 0] if (self.quality and rec["vis"] is not None) else None
        loss, _, st = fdta_contrastive(z, rec["ids"], rec["giou"], self.temp, self.giou_min, contam=contam, quality_pos=self.quality_pos)
        return {"id_embed": loss}, st

    def loss(self, recs, z_flat, device):
        """Loss terms from ``gather``'s records and the head's output on its concatenation (same order)."""
        losses, team_losses, stats, order_losses, order_n = [], [], [], [], [0, 0]
        off = 0
        if self.order:
            s_flat, z_flat = z_flat[:, -1], z_flat[:, :-1]
        for rec in recs:
            if rec is None:
                continue
            z = z_flat[off: off + len(rec["embeds"])]
            s = s_flat[off: off + len(rec["embeds"])] if self.order else None
            off += len(rec["embeds"])
            if self.team and rec["teams"] is None:
                raise RuntimeError("ID_EMBED_TEAM needs GT team labels: a per-sequence gt/gt_team.txt and Hockey(load_team=True).")
            terms, st = self._fdta(z, rec) if self.mode == "fdta" else window_id_embed_loss(
                z, rec["ids"], rec["frames"], rec["boxes"], rec["rink_xy"], temp=self.temp, hard_weight=self.hard_weight,
                hard_iou=self.hard_iou, hard_rink_m=self.hard_rink_m, hard_frames=self.hard_frames,
                teams=rec["teams"] if self.team else None, team_temp=self.team_temp,
                contam=rec["vis"][:, 0] if (self.quality and rec["vis"] is not None) else None,
                quality_pos=self.quality_pos, quality_neg=self.quality_neg)
            if self.order and rec["vis"] is not None:
                lo, npair, ncorr = window_order_loss(s, rec["frames"], rec["boxes"], rec["vis"][:, 1], rec["vis"][:, 2],
                                                    self.order_gap, self.order_conf, self.order_iou)
                order_losses.append(lo); order_n[0] += npair; order_n[1] += ncorr
            losses.append(terms["id_embed"])
            if "id_embed_team" in terms:
                team_losses.append(terms["id_embed_team"])
            stats.append(st)
        dev = device
        # no window with a match: a zero that still touches the head's (empty) output, so the graph stays connected
        raw = torch.stack(losses).mean() if losses else z_flat.sum() * 0.0
        out = {"id_embed": raw}
        total = self.weight * raw
        if self.team:
            raw_t = torch.stack(team_losses).mean() if team_losses else torch.zeros((), device=dev)
            out["id_embed_team"] = raw_t
            total = total + self.team_weight * raw_t
        if self.order:
            raw_o = torch.stack(order_losses).mean() if order_losses else s_flat.sum() * 0.0
            out["order"] = raw_o
            total = total + self.order_weight * raw_o
        out["total"] = total
        agg = {}
        for k in ("pos_sim", "neg_sim", "hard_sim"):
            v = [s[k] for s in stats if s[k] == s[k]]
            agg[f"id_embed_{k}"] = sum(v) / len(v) if v else float("nan")
        agg["id_embed_n_hard"] = float(sum(s["n_hard"] for s in stats))
        agg["id_embed_n_anchor"] = float(sum(s["n_anchor"] for s in stats))
        if self.order:
            agg["order_n_pairs"] = float(order_n[0])
            agg["order_acc"] = order_n[1] / order_n[0] if order_n[0] else float("nan")
        return out, agg
