# IHC: FDTA-style Spatial (depth) Adapter for the RF-DETR detector (cfg SPATIAL_ADAPTER, default off: no module, no loss).
# Port of github.com/Spongebobbbbbbbb/FDTA (models/Spatial_Adapter, MIT) to our single-level RF-DETR:
#   * DepthPredictor on the (detached) encoder memory: 1x1 proj + GroupNorm, two 3x3 conv blocks, a 1x1 classifier over
#     ``num_bins + 1`` LID depth bins (the extra class = invalid / padding), softmax-weighted depth, a 1-layer depth
#     transformer encoder and an interpolated depth positional embedding (``nn.Embedding(int(dmax) + 1, C)``).
#   * A depth cross-attention in every decoder layer, after the deformable cross-attention and before the FFN
#     (query = decoder state without query_pos, key = value = depth embedding), zero-initialised so the detector starts
#     as the baseline. The depth embedding is predicted from RGB: nothing but the image is needed at inference.
#   * DDN loss: LID bin targets from the pseudo-label depth map resized to the logit grid, focal loss (alpha 0.25,
#     gamma 2) on the softmax over bins, foreground (inside any GT box) pixels weighted ``fg_weight`` (6) vs 1.
# Deviations from FDTA, on purpose: one feature level (RF-DETR P4) so no multi-level fusion; the loss is a weighted per-pixel
# mean (FDTA's extra x B / num_boxes scaling is dropped; the weight is a config knob); depth targets come from our
# Video Depth Anything maps normalised per sequence to 0..255 by data/depth.py.
# See obsidian-vault/sessions (2026-11-27 mask/depth losses).
import math
import types

import torch
import torch.nn as nn
import torch.nn.functional as F


def lid_bin_size(num_bins: int, dmin: float, dmax: float) -> float:
    return 2.0 * (dmax - dmin) / (num_bins * (1 + num_bins))


def lid_bin_values(num_bins: int, dmin: float, dmax: float) -> torch.Tensor:
    """(num_bins + 1,) representative depth per bin (FDTA's table; the last entry is dmax)."""
    size = lid_bin_size(num_bins, dmin, dmax)
    i = torch.arange(num_bins, dtype=torch.float32)
    vals = (i + 0.5).pow(2) * size / 2 - size / 8 + dmin
    return torch.cat([vals, torch.tensor([dmax], dtype=torch.float32)])


def lid_bin_targets(depth: torch.Tensor, num_bins: int, dmin: float, dmax: float) -> torch.Tensor:
    """Depth map (any shape) -> int64 bin index; out-of-range / non-finite / padded pixels -> ``num_bins`` (the extra class)."""
    size = lid_bin_size(num_bins, dmin, dmax)
    idx = -0.5 + 0.5 * torch.sqrt(1 + 8 * (depth - dmin).clamp(min=0) / size)
    bad = (depth < dmin) | ~torch.isfinite(idx) | (idx < 0) | (idx > num_bins)
    idx = torch.where(bad, torch.full_like(idx, num_bins), idx)
    return idx.to(torch.int64)


def ddn_loss(logits: torch.Tensor, depth: torch.Tensor, boxes_xyxy: list, num_bins: int, dmin: float, dmax: float,
             fg_weight: float = 6.0, alpha: float = 0.25, gamma: float = 2.0):
    """logits (B, num_bins + 1, h, w); depth (B, H, W) pseudo-label map (0 = invalid); boxes_xyxy: B tensors (N_b, 4) in
    logit-grid pixels. Weighted per-pixel mean of the focal loss; foreground pixels weigh ``fg_weight``."""
    B, _, h, w = logits.shape
    d = F.interpolate(depth[:, None].float(), size=(h, w), mode="bilinear", align_corners=False)[:, 0]
    tgt = lid_bin_targets(d, num_bins, dmin, dmax)
    logp = F.log_softmax(logits.float(), dim=1)
    logp_t = logp.gather(1, tgt[:, None])[:, 0]
    fl = -alpha * (1 - logp_t.exp()).pow(gamma) * logp_t                      # (B, h, w)
    fg = torch.zeros(B, h, w, dtype=torch.bool, device=logits.device)
    for b, bx in enumerate(boxes_xyxy):
        for x0, y0, x1, y1 in bx.tolist():
            fg[b, max(int(math.floor(y0)), 0):int(math.ceil(y1)), max(int(math.floor(x0)), 0):int(math.ceil(x1))] = True
    wgt = torch.where(fg, torch.full_like(fl, fg_weight), torch.ones_like(fl))
    return (fl * wgt).sum() / wgt.sum().clamp(min=1.0)


class _DepthEncoderLayer(nn.Module):
    """FDTA depth_encoder: post-norm transformer encoder layer, q = k = src + pos."""

    def __init__(self, d=256, nhead=8, ffn=256, dropout=0.1):
        super().__init__()
        self.attn = nn.MultiheadAttention(d, nhead, dropout=dropout, batch_first=True)
        self.l1, self.l2 = nn.Linear(d, ffn), nn.Linear(ffn, d)
        self.n1, self.n2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.do, self.do1, self.do2 = nn.Dropout(dropout), nn.Dropout(dropout), nn.Dropout(dropout)

    def forward(self, x, pos, key_padding_mask):
        q = x + pos
        x = self.n1(x + self.do1(self.attn(q, q, x, key_padding_mask=key_padding_mask, need_weights=False)[0]))
        return self.n2(x + self.do2(self.l2(self.do(F.relu(self.l1(x))))))


class DepthPredictor(nn.Module):
    def __init__(self, hidden=256, num_bins=150, dmin=1e-3, dmax=256.0):
        super().__init__()
        self.num_bins, self.dmin, self.dmax = int(num_bins), float(dmin), float(dmax)
        self.proj = nn.Sequential(nn.Conv2d(hidden, hidden, 1), nn.GroupNorm(32, hidden))
        blk = lambda: [nn.Conv2d(hidden, hidden, 3, padding=1), nn.GroupNorm(32, hidden), nn.ReLU(inplace=True)]
        self.depth_head = nn.Sequential(*blk(), *blk())
        self.depth_classifier = nn.Conv2d(hidden, self.num_bins + 1, 1)
        self.encoder = _DepthEncoderLayer(hidden)
        self.depth_pos_embed = nn.Embedding(int(self.dmax) + 1, hidden)
        # NOT a registered buffer: DDP broadcasts buffers in place at every forward, and with several forwards before one backward
        # (no-grad frames, checkpointed chunks) that bumped the saved tensor version and crashed backward (job mq-c4, 2026-11-27).
        self._bin_values = lid_bin_values(self.num_bins, self.dmin, self.dmax)

    def interpolate_depth_embed(self, depth):
        d = depth.clamp(0, self.depth_pos_embed.num_embeddings - 1 - 1e-4)
        lo = d.floor().long()
        hi = (lo + 1).clamp(max=self.depth_pos_embed.num_embeddings - 1)
        t = (d - lo.float())[..., None]
        return (1 - t) * self.depth_pos_embed(lo) + t * self.depth_pos_embed(hi)

    def forward(self, src, mask, pos):
        """src (B, C, h, w) detached encoder map, mask (B, h, w) True = padding, pos (B, C, h, w).
        -> logits (B, bins+1, h, w), memory (B, h*w, C), key_padding_mask (B, h*w)."""
        x = self.depth_head(self.proj(src))
        logits = self.depth_classifier(x)
        probs = logits.softmax(dim=1)
        bv = self._bin_values.to(device=probs.device, dtype=probs.dtype)
        weighted = (probs * bv[None, :, None, None]).sum(1)                                          # (B, h, w)
        B, C, h, w = x.shape
        kpm = mask.flatten(1)
        feat = self.encoder(x.flatten(2).transpose(1, 2), pos.flatten(2).transpose(1, 2), kpm)
        mem = feat + self.interpolate_depth_embed(weighted).flatten(1, 2)
        return logits, mem, kpm


def _depth_forward_post(self, tgt, memory, tgt_mask=None, memory_mask=None, tgt_key_padding_mask=None,
                        memory_key_padding_mask=None, pos=None, query_pos=None, query_sine_embed=None, is_first=False,
                        reference_points=None, spatial_shapes=None, level_start_index=None):
    """rfdetr TransformerDecoderLayer.forward_post + FDTA's depth cross-attention before the FFN."""
    bs, num_queries, _ = tgt.shape
    q = k = tgt + query_pos
    v = tgt
    if self.training:
        q = torch.cat(q.split(num_queries // self.group_detr, dim=1), dim=0)
        k = torch.cat(k.split(num_queries // self.group_detr, dim=1), dim=0)
        v = torch.cat(v.split(num_queries // self.group_detr, dim=1), dim=0)
    tgt2 = self.self_attn(q, k, v, attn_mask=tgt_mask, key_padding_mask=tgt_key_padding_mask, need_weights=False)[0]
    if self.training:
        tgt2 = torch.cat(tgt2.split(bs, dim=0), dim=1)
    tgt = self.norm1(tgt + self.dropout1(tgt2))
    tgt2 = self.cross_attn(self.with_pos_embed(tgt, query_pos), reference_points, memory, spatial_shapes,
                           level_start_index, memory_key_padding_mask)
    tgt = self.norm2(tgt + self.dropout2(tgt2))
    depth = getattr(self, "_depth_ctx", None)
    if depth is not None:                                                                      # FDTA depth cross-attention
        mem, kpm = depth
        tgt2 = self.cross_attn_depth(tgt, mem, mem, key_padding_mask=kpm, need_weights=False)[0]
        tgt = self.norm_depth(tgt + self.dropout_depth(tgt2))
    tgt2 = self.linear2(self.dropout(self.activation(self.linear1(tgt))))
    return self.norm3(tgt + self.dropout3(tgt2))


class SpatialAdapter(nn.Module):
    """Owns the DepthPredictor and patches an RF-DETR (LWDETR) in place: every decoder layer gets a zero-initialised depth
    cross-attention and a forward pre-hook on ``lwdetr.transformer`` runs the predictor on the (detached) memory. The last
    forward's depth logits are kept in ``self.last`` (training: the DDN loss reads them)."""

    def __init__(self, lwdetr, hidden=256, num_bins=150, dmin=1e-3, dmax=256.0, nhead=8, dropout=0.1):
        super().__init__()
        self.predictor = DepthPredictor(hidden, num_bins, dmin, dmax)
        self.last = None
        self._layers = list(lwdetr.transformer.decoder.layers)
        self._extra = nn.ModuleList()
        for layer in self._layers:
            layer.cross_attn_depth = nn.MultiheadAttention(hidden, nhead, dropout=dropout, batch_first=True)
            nn.init.zeros_(layer.cross_attn_depth.out_proj.weight)
            nn.init.zeros_(layer.cross_attn_depth.out_proj.bias)
            layer.dropout_depth = nn.Dropout(dropout)
            layer.norm_depth = nn.LayerNorm(hidden)
            layer.forward_post = types.MethodType(_depth_forward_post, layer)
            layer._depth_ctx = None
        lwdetr.transformer.register_forward_pre_hook(self._pre_hook)
        lwdetr.transformer.register_forward_hook(self._post_hook)
        lwdetr.spatial_adapter = self                       # params appear as detr.spatial_adapter.* (detector LR group)
        self.cfg = dict(num_bins=int(num_bins), dmin=float(dmin), dmax=float(dmax))

    def _pre_hook(self, module, args):
        srcs, masks, pos_embeds = args[0], args[1], args[2]
        logits, mem, kpm = self.predictor(srcs[0].detach(), masks[0], pos_embeds[0])
        self.last = {"logits": logits, "mask": masks[0]}
        for layer in self._layers:
            layer._depth_ctx = (mem, kpm)

    def _post_hook(self, module, args, output):
        for layer in self._layers:
            layer._depth_ctx = None


def batch_depth_loss(detr_outputs, annotations, metas, mask, cfg: dict):
    """DDN loss of one training batch. ``detr_outputs`` has ``depth_logits`` (B*T, bins+1, h, w) in (b t) order and
    ``depth_canvas`` (the padded square side the detector saw), ``annotations`` the normalised cxcywh GT boxes, ``metas`` the
    per-frame ``gt_depth`` (1/4-resolution map of the augmented image), ``mask`` (B, T, H, W) the batch padding mask.
    Frames without a depth map are left out. Returns (loss, n_frames) or (None, 0)."""
    logits = detr_outputs["depth_logits"]
    S = int(detr_outputs["depth_canvas"][0].item())
    Sd = (S + 3) // 4
    B, T = len(annotations), len(annotations[0])
    h, w = logits.shape[-2:]
    keep, canvases, boxes = [], [], []
    for b in range(B):
        for t in range(T):
            d = metas[b][t].get("gt_depth")
            if d is None:
                continue
            m = mask[b, t]
            Hi, Wi = int((~m).any(1).sum()), int((~m).any(0).sum())
            canvas = torch.zeros(Sd, Sd, device=logits.device)
            hh, ww = min(d.shape[0], Sd), min(d.shape[1], Sd)
            canvas[:hh, :ww] = d[:hh, :ww].to(logits.device)
            cx, cy, bw, bh = annotations[b][t]["bbox"].to(logits.device).float().unbind(-1)
            xyxy = torch.stack([(cx - bw / 2) * Wi, (cy - bh / 2) * Hi, (cx + bw / 2) * Wi, (cy + bh / 2) * Hi], -1)
            boxes.append(xyxy * torch.tensor([w / S, h / S, w / S, h / S], device=logits.device))
            canvases.append(canvas)
            keep.append(b * T + t)
    if not keep:
        return None, 0
    idx = torch.tensor(keep, device=logits.device)
    loss = ddn_loss(logits[idx], torch.stack(canvases), boxes, cfg["num_bins"], cfg["dmin"], cfg["dmax"], fg_weight=cfg["fg_weight"])
    return loss, len(keep)
