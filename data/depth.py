# IHC: pseudo-label depth maps for the FDTA-style Spatial Adapter (cfg SPATIAL_ADAPTER; training only).
# Maps are Video Depth Anything (relative inverse depth) written by ~/depth_work/run_depth.py as
# <DEPTH_DIR>/<split>/<sequence>.npz {depth: (T, h, w) float16 at ~1/4 resolution, frames}; T index = 0-based frame index.
import os

import numpy as np
import torch
import torch.nn.functional as F


def load_sequence_depth(depth_dir: str, split: str, sequence: str) -> torch.Tensor | None:
    """(T, h, w) float32 in [0, 255]: the sequence's 99.9th percentile maps to 255 (FDTA normalises by the sequence maximum),
    so depth values are comparable across the frames of one sequence. None without the file."""
    path = os.path.join(depth_dir, split, f"{sequence}.npz")
    if not os.path.isfile(path):
        return None
    d = np.load(path)["depth"].astype(np.float32)
    top = float(np.percentile(d, 99.9))
    if not np.isfinite(top) or top <= 0:
        return None
    return torch.from_numpy(np.clip(d / top * 255.0, 0.0, 255.0))


def warp_depth(depth: torch.Tensor, aug: dict, orig_wh: tuple, stride: int = 4) -> torch.Tensor:
    """Resample the original-frame depth map onto the augmented image grid at 1/``stride`` resolution.
    ``aug`` is the rink-code augmentation record (x' = ax x + bx, y' = ay y + by, current size w x h), ``orig_wh`` the original
    image size. Edge pixels replicate the border (zero padding would blend the outermost row/column toward 0 = invalid)."""
    W0, H0 = orig_wh
    oh, ow = max(1, int(round(aug["h"] / stride))), max(1, int(round(aug["w"] / stride)))
    xs = ((torch.arange(ow, dtype=torch.float32) + 0.5) * stride - aug["bx"]) / aug["ax"]
    ys = ((torch.arange(oh, dtype=torch.float32) + 0.5) * stride - aug["by"]) / aug["ay"]
    gx, gy = 2.0 * xs / W0 - 1.0, 2.0 * ys / H0 - 1.0
    grid = torch.stack(torch.meshgrid(gy, gx, indexing="ij")[::-1], dim=-1)[None]      # (1, oh, ow, 2) as (x, y)
    out = F.grid_sample(depth[None, None].float(), grid, mode="bilinear", padding_mode="border", align_corners=False)
    return out[0, 0]


class DepthCache:
    """Bounded per-worker cache of sequence depth maps (FIFO). An unbounded dict grew by ~11 MB per sequence per dataloader worker
    and the host OOM-killed job mq-c4 at epoch 6 (SIGKILL, 2026-11-27 23:32); a window touches one sequence, so a few entries suffice."""

    def __init__(self, max_items: int = 4):
        self.max_items = int(max_items)
        self._d: dict = {}

    def get(self, key, loader):
        if key not in self._d:
            if len(self._d) >= self.max_items:
                self._d.pop(next(iter(self._d)))
            self._d[key] = loader()
        return self._d[key]

    def __len__(self):
        return len(self._d)
