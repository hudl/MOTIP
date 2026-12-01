# IHC: FDTA-style Temporal Adapter for the MOTIP ID decoder's trajectory history (cfg TEMPORAL_ADAPTER, default off: no module).
# Port of github.com/Spongebobbbbbbbb/FDTA models/fdta/Temporal_Adapter.py (History_motion_embedding, MIT): a stack of 6 post-norm transformer
# encoder layers (8 heads, FFN 512, dropout 0.1, ReLU) run over the TIME axis of every track's history of detector embeddings, with
#   * q = k = x + pos, v = x at every layer (sine positions 1..T, temperature 10000, no scaling: what their forward() actually does);
#   * a causal mask (a step never attends to a later step) OR-ed with a key mask for missing steps, the diagonal always allowed;
#   * no loss of its own: it is trained through the ID cross-entropy (and the identity loss on the detector).
# It transforms only the trajectory (history) features, before TrajectoryModeling; the current-frame (unknown) features are untouched.
# Deviation, on purpose: the output is  x + gate * (enc(x) - x)  with a per-channel gate initialised at 0, so a checkpoint trained without the adapter
# is reproduced exactly at step 0 and the pretrained ID decoder is not fed unfamiliar features (FDTA trains it from scratch and uses enc(x) directly:
# TEMPORAL_ADAPTER_GATE_INIT: 1.0 gives that). Missing steps keep their input.
# At inference the whole stored history is re-encoded at every frame (no cache), as in FDTA.
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def sine_positions(T: int, d_model: int, device, dtype) -> torch.Tensor:
    """(1, T, d_model): positions 1..T, sin on even / cos on odd channels, temperature 10000, no normalisation (FDTA's PositionEmbeddingSine
    ignores its ``normalize`` flag in this call)."""
    pos = torch.arange(1, T + 1, device=device, dtype=torch.float32)[:, None]
    div = torch.exp(torch.arange(0, d_model, 2, device=device, dtype=torch.float32) * (-math.log(10000.0) / d_model))
    pe = torch.zeros(T, d_model, device=device)
    pe[:, 0::2] = torch.sin(pos * div)
    pe[:, 1::2] = torch.cos(pos * div)
    return pe[None].to(dtype)


class _Layer(nn.Module):
    def __init__(self, d_model: int, nhead: int, ffn: int, dropout: float):
        super().__init__()
        self.attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout, batch_first=True)
        self.l1, self.l2 = nn.Linear(d_model, ffn), nn.Linear(ffn, d_model)
        self.n1, self.n2 = nn.LayerNorm(d_model), nn.LayerNorm(d_model)
        self.d0, self.d1, self.d2 = nn.Dropout(dropout), nn.Dropout(dropout), nn.Dropout(dropout)

    def forward(self, x, pos, attn_mask):
        q = x + pos
        x = self.n1(x + self.d1(self.attn(q, q, x, attn_mask=attn_mask, need_weights=False)[0]))
        return self.n2(x + self.d2(self.l2(self.d0(F.relu(self.l1(x))))))


class TemporalAdapter(nn.Module):
    def __init__(self, d_model: int = 256, nhead: int = 8, ffn: int = 512, dropout: float = 0.1, num_layers: int = 6,
                 gate_init: float = 0.0, max_steps: int = 0):
        super().__init__()
        self.d_model, self.nhead, self.max_steps = d_model, nhead, int(max_steps)
        self.layers = nn.ModuleList(_Layer(d_model, nhead, ffn, dropout) for _ in range(num_layers))
        self.gate = nn.Parameter(torch.full((d_model,), float(gate_init)))

    def encode(self, x: torch.Tensor, missing: torch.Tensor) -> torch.Tensor:
        """x (S, T, C) per-track histories, missing (S, T) True = no observation at that step."""
        S, T, _ = x.shape
        pos = sine_positions(T, self.d_model, x.device, x.dtype)
        mask = torch.triu(torch.ones(T, T, dtype=torch.bool, device=x.device), 1)[None] | missing[:, None, :]      # (S, T, T), True = blocked
        idx = torch.arange(T, device=x.device)
        mask[:, idx, idx] = False                                                                                # every step may see itself
        mask = mask.repeat_interleave(self.nhead, dim=0)
        for layer in self.layers:
            x = layer(x, pos, mask)
        return x

    def forward(self, seq_info: dict) -> dict:
        x0 = seq_info["trajectory_features"]                      # (B, G, T, N, C)
        missing = seq_info["trajectory_masks"].bool()             # (B, G, T, N), True = missing
        B, G, T, N, C = x0.shape
        if T == 0 or N == 0 or B * G == 0:
            return seq_info
        lo = max(0, T - self.max_steps) if self.max_steps > 0 else 0            # optional cap: only the last max_steps steps are encoded
        x = x0[:, :, lo:].permute(0, 1, 3, 2, 4).reshape(B * G * N, T - lo, C)
        m = missing[:, :, lo:].permute(0, 1, 3, 2).reshape(B * G * N, T - lo)
        y = self.encode(x, m).reshape(B, G, N, T - lo, C).permute(0, 1, 3, 2, 4)
        x_new = x0[:, :, lo:] + self.gate.to(y.dtype) * (y - x0[:, :, lo:])
        x_new = torch.where(missing[:, :, lo:, :, None], x0[:, :, lo:], x_new)
        seq_info["trajectory_features"] = torch.cat([x0[:, :, :lo], x_new], dim=2) if lo else x_new
        return seq_info
