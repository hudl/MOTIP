# IHC: front/behind (camera-axis) attention bias for the MOTIP ID decoder (cfg FEET_Y_BIAS, default off). For every
# (query, key) token pair the decoder's attention logits get a learned per-layer, per-head bias that is a piecewise-linear
# function of the SIGNED image feet-y offset between the two tokens, in units of their mean box height:
#     s = (feet_y_key - feet_y_query) / (0.5 * (h_key + h_query)),   feet_y = cy + h / 2   (normalised cxcywh boxes)
# s > 0: the key's feet are lower in the image = the key is nearer the camera than the query.
# Why: at a crossing, lateral positions exchange but the front/behind order mostly holds. On 1,260 contacts the
# before/after pairing test keeps 78.6% of pairs with image feet y vs 72.8% with the rink 2-D distance that RinkDistBias
# sees (norm only, no direction): obsidian-vault/sessions/2026-11-27-mask-depth-losses.md (depth section, Addendum 10).
# It sits next to RinkDistBias (which stays as is) and reads only the token boxes already in seq_info, at training and
# inference alike. Tables start at zero (step 0 == the decoder without it); a pair where either box has no height
# (masked slot) gets exactly zero.

import torch
import torch.nn as nn

from models.motip.rink_dist_bias import bias_from_table

# Knots (box heights), signed and symmetric; offsets beyond the end knots use the end values. Dense near 0 (contacts).
DEFAULT_KNOTS_H = (-4.0, -3.0, -2.0, -1.5, -1.0, -0.75, -0.5, -0.3, -0.15, -0.05, 0.0,
                   0.05, 0.15, 0.3, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 4.0)


def feet_y_offset(boxes_q: torch.Tensor, boxes_k: torch.Tensor, eps: float = 1e-6):
    """Signed feet-y offset of every (query, key) pair in mean box heights.

    Args:
        boxes_q: (B, Lq, 4) cxcywh normalised.  boxes_k: (B, Lk, 4).
    Returns:
        ``(s, valid)``: s (B, Lq, Lk) float32 (0 where invalid), valid (B, Lq, Lk) bool (both boxes finite with height > eps).
    """
    q = boxes_q.detach().float()
    k = boxes_k.detach().float().to(q.device)
    vq = torch.isfinite(q).all(-1) & (q[..., 3] > eps)
    vk = torch.isfinite(k).all(-1) & (k[..., 3] > eps)
    valid = vq[:, :, None] & vk[:, None, :]
    q = torch.nan_to_num(q, nan=0.0, posinf=0.0, neginf=0.0)
    k = torch.nan_to_num(k, nan=0.0, posinf=0.0, neginf=0.0)
    fq = q[..., 1] + 0.5 * q[..., 3]
    fk = k[..., 1] + 0.5 * k[..., 3]
    h = 0.5 * (q[..., 3][:, :, None] + k[..., 3][:, None, :])
    s = (fk[:, None, :] - fq[:, :, None]) / h.clamp(min=eps)
    s = torch.where(valid, s, torch.zeros_like(s))
    return s, valid


def signed_interp(s: torch.Tensor, valid: torch.Tensor, knots: torch.Tensor):
    """Interpolation of ``s`` on increasing ``knots`` (any sign), clamped to the end knots -> ``(lo, frac, valid)`` in the
    layout ``bias_from_table`` takes."""
    kn = knots.to(device=s.device, dtype=torch.float32)
    x = s.clamp(min=float(kn[0]), max=float(kn[-1]))
    lo = (torch.searchsorted(kn, x.contiguous(), right=True) - 1).clamp(min=0, max=kn.numel() - 2)
    frac = ((x - kn[lo]) / (kn[lo + 1] - kn[lo])).clamp(0.0, 1.0)
    return lo, frac, valid


class FeetYBias(nn.Module):
    """Learned bias tables over the signed feet-y offset: ``cross`` (num_layers, K, H) for the unknown -> trajectory
    cross-attention and, with ``self_attn``, ``self_`` (num_layers - 1, K, H) for the unknown <-> unknown (same frame)
    self-attention of layers 1... Zero-initialised. Same call pattern as RinkDistBias."""

    def __init__(self, num_layers: int, n_heads: int, knots_h=DEFAULT_KNOTS_H, self_attn: bool = True):
        super().__init__()
        knots = torch.as_tensor([float(k) for k in knots_h], dtype=torch.float32)
        assert knots.numel() >= 2 and bool((knots[1:] > knots[:-1]).all()), knots_h
        self.register_buffer("knots", knots, persistent=False)
        self.cross = nn.Parameter(torch.zeros(num_layers, knots.numel(), n_heads))
        self.self_ = nn.Parameter(torch.zeros(max(num_layers - 1, 0), knots.numel(), n_heads)) if self_attn else None

    def interp(self, boxes_q, boxes_k):
        s, valid = feet_y_offset(boxes_q, boxes_k)
        return signed_interp(s, valid, self.knots)

    def cross_bias(self, layer: int, interp) -> torch.Tensor:
        lo, frac, valid = interp
        return bias_from_table(self.cross[layer], lo, frac, valid)

    def self_bias(self, layer: int, interp) -> torch.Tensor | None:
        """``layer`` is the decoder layer (>= 1); its self-attention uses table row ``layer - 1``."""
        if self.self_ is None or interp is None:
            return None
        lo, frac, valid = interp
        return bias_from_table(self.self_[layer - 1], lo, frac, valid)
