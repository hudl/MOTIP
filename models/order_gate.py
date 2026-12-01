# IHC: depth-order ("who is nearer the camera") gate for the MOTIP runtime tracker. Inference only, off by default.
#
# On a broadcast camera the player whose feet are lower in the image is nearer. Across a crossing that nearer / farther
# order of two players is stable (97% of 929 crossing windows, 92% of the time it is clear on both sides; the same
# holds when the two players swap left / right in the image). Each token gets a signed score ``s`` in [-1, 1]: the mean
# over its image-space neighbours of tanh((feet_y_i - feet_y_j) / (tau * mean_height)); +1 = nearer than its
# neighbours, -1 = farther, 0 = no neighbour or a tie. A track remembers the score it had the last frame it was NOT in
# contact with a neighbour (box IoU >= contact_iou); during contact the memory is frozen. At assignment, a detection in
# contact whose current score opposes the track's remembered score has its (detection, track) ID score scaled down.
import torch


def order_scores(boxes_px: torch.Tensor, radius: float = 2.0, tau: float = 0.15, contact_iou: float = 0.05):
    """Signed nearness score per box.

    Args:
        boxes_px: (D, 4) cx, cy, w, h in pixels.
        radius: neighbours are boxes whose centre is within ``radius`` mean box heights.
        tau: tie softness, in mean box heights (|feet dy| >> tau * h saturates to +-1).
        contact_iou: a box is "in contact" when any neighbour overlaps it with at least this IoU.
    Returns:
        ``(s, n_nb, contact)``: s (D,) float in [-1, 1], n_nb (D,) long neighbour count, contact (D,) bool.
    """
    d = boxes_px.shape[0]
    b = boxes_px.float()
    if d < 2:
        z = torch.zeros(d, device=b.device)
        return z, torch.zeros(d, dtype=torch.long, device=b.device), torch.zeros(d, dtype=torch.bool, device=b.device)
    cx, cy, w, h = b.unbind(-1)
    feet = cy + h / 2
    hbar = (0.5 * (h[:, None] + h[None, :])).clamp(min=1.0)
    eye = torch.eye(d, dtype=torch.bool, device=b.device)
    dist = torch.sqrt((cx[:, None] - cx[None, :]) ** 2 + (cy[:, None] - cy[None, :]) ** 2) / hbar
    nb = (dist < radius) & ~eye
    rel = torch.tanh((feet[:, None] - feet[None, :]) / (tau * hbar))
    n = nb.sum(1)
    s = (rel * nb).sum(1) / n.clamp(min=1)
    x0, x1, y0, y1 = cx - w / 2, cx + w / 2, cy - h / 2, cy + h / 2
    iw = (torch.minimum(x1[:, None], x1[None, :]) - torch.maximum(x0[:, None], x0[None, :])).clamp(min=0)
    ih = (torch.minimum(y1[:, None], y1[None, :]) - torch.maximum(y0[:, None], y0[None, :])).clamp(min=0)
    inter = iw * ih
    area = w * h
    iou = inter / (area[:, None] + area[None, :] - inter).clamp(min=1e-6)
    contact = ((iou >= contact_iou) & nb).any(1)
    return s, n, contact


def order_penalty(s_det: torch.Tensor, contact_det: torch.Tensor, mem: torch.Tensor, margin: float = 0.1) -> torch.Tensor:
    """(D, N) penalty in [0, 1 - margin]: how strongly detection d's current order opposes track n's remembered order.
    Zero for detections not in contact and for tracks with no remembered order."""
    prod = s_det[:, None] * mem[None, :]
    pen = (-prod - margin).clamp(min=0.0)
    return pen * contact_det[:, None].to(pen.dtype)
