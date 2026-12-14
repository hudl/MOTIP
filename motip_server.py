"""Persistent MOTIP inference server.

Loads the model once on startup, then processes sequences on demand.
Protocol: reads JSON-line requests from stdin, writes JSON-line responses to stdout.

Request format:
  {"seq_dir": "/path/to/seq_dir", "seq_name": "t3_123"}
  seq_dir must contain img1/ with numbered .jpg files and seqinfo.ini.

Response format:
  {"status": "ok", "tracks": {<frame_1indexed>: [{"track_id": int, "bbox": [x1,y1,x2,y2]}]}}
  or {"status": "error", "message": "..."}

Startup signal: prints "MOTIP_READY" to stdout when model is loaded.
"""
import json
import logging
import os
import sys
import time
if __name__ == "__main__":
    import multiprocessing
    multiprocessing.set_start_method("fork", force=True)

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision.transforms import v2

# Add MOTIP to path
MOTIP_ROOT = os.environ.get("MOTIP_ROOT", "/workspaces/sip-tracking-experiments/third_party/MOTIP")
sys.path.insert(0, os.path.join(MOTIP_ROOT, "models", "ops"))
sys.path.insert(0, MOTIP_ROOT)

from utils.misc import yaml_to_dict
from configs.util import load_super_config, update_config
from data.seq_dataset import SeqDataset
from models.runtime_tracker import RuntimeTracker, FixedLagTracker, QuarantineRewriter, ConfirmFilter
from models.lookahead_tracker import LookaheadTracker
from models.motip import build as build_motip
from models.misc import load_checkpoint
from accelerate import Accelerator
from utils.nested_tensor import nested_tensor_from_tensor_list


def load_model(config_path: str, checkpoint_path: str):
    """Load MOTIP model and return (model, config, accelerator).

    If MOTIP_TRT_ENGINE is set, the RF-DETR detector is replaced with a
    TensorRT engine; only the trajectory/ID decoder weights are loaded from
    the checkpoint.  The returned accelerator is None in that case (the TRT
    wrapper has no PyTorch parameters to prepare).
    """
    cfg = yaml_to_dict(config_path)
    cfg = load_super_config(cfg, cfg.get("SUPER_CONFIG_PATH"))

    trt_engine_path = os.environ.get("MOTIP_TRT_ENGINE", "")
    if trt_engine_path:
        sys.path.insert(0, os.path.join(MOTIP_ROOT, "trt"))
        from trt_wrapper import load_engine, TRTDetectorWrapper

        model, _ = build_motip(config=cfg)
        # Load only non-detector weights (trajectory_modeling + id_decoder).
        ck = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        raw = ck.get("model", ck.get("state_dict", ck))
        model_sd = model.state_dict()
        filtered = {
            k: v for k, v in raw.items()
            if not k.startswith("detr.base.")
            and k in model_sd
            and model_sd[k].shape == v.shape
        }
        model.load_state_dict(filtered, strict=False)
        model.cuda().eval()

        engine = load_engine(trt_engine_path)
        trt_res = int(os.environ.get("MOTIP_TRT_RES", "576"))
        object.__setattr__(model, "detr", TRTDetectorWrapper(engine, res=trt_res))
        sys.stderr.write(
            f"MOTIP server: TRT engine loaded from {trt_engine_path} (res={trt_res})\n"
        )
        return model, cfg, None

    accelerator = Accelerator()
    model, _ = build_motip(config=cfg)
    load_checkpoint(model, path=checkpoint_path)
    model = accelerator.prepare(model)
    model.eval()
    return model, cfg, accelerator


class NumpySeqDataset(Dataset):
    """SeqDataset variant that serves in-memory BGR numpy frames instead of JPEG files.

    Skips the encode→write→read→decode cycle. The transform pipeline is
    identical to SeqDataset; only _load differs.
    """

    def __init__(self, frames, vid_w, vid_h, max_shorter=800, max_longer=1536,
                 size_divisibility=0, dtype=torch.float32):
        self.frames = frames
        self.vid_w = vid_w
        self.vid_h = vid_h
        self.size_divisibility = size_divisibility
        self.dtype = dtype
        self.transform = v2.Compose([
            v2.Resize(size=max_shorter, max_size=max_longer),
            v2.ToImage(),
            v2.ToDtype(torch.float32, scale=True),
            v2.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])

    def __len__(self):
        return len(self.frames)

    def __getitem__(self, item):
        image = self._load(self.frames[item])
        transformed_image = self.transform(image)
        if self.dtype != torch.float32:
            transformed_image = transformed_image.to(self.dtype)
        return nested_tensor_from_tensor_list([transformed_image], self.size_divisibility), item

    def seq_hw(self):
        return self.vid_h, self.vid_w

    @staticmethod
    def _load(frame):
        # OpenCV gives BGR; PIL expects RGB.
        return Image.fromarray(np.ascontiguousarray(frame[:, :, ::-1]))


def run_detr_pass(model, cfg, frames: list, vid_w: int, vid_h: int) -> list:
    """DETR-only forward over all frames. Returns a list of per-frame detection tuples.

    Each element is ``(scores, categories, boxes, output_embeds)`` — CPU tensors,
    already threshold-filtered by ``RuntimeTracker._get_activate_detections``.
    Pass this as ``det_cache`` to ``run_sequence_from_frames`` to skip re-running
    the backbone in the ID-assignment pass.
    """
    dtype_str = cfg.get("INFERENCE_DTYPE", "FP32")
    dtype = torch.float16 if dtype_str == "FP16" else torch.float32

    dataset = NumpySeqDataset(
        frames=frames,
        vid_w=vid_w,
        vid_h=vid_h,
        max_shorter=cfg.get("INFERENCE_MAX_SHORTER", 800),
        max_longer=cfg.get("INFERENCE_MAX_LONGER", 1536),
        size_divisibility=cfg.get("SIZE_DIVISIBILITY", 0),
        dtype=dtype,
    )
    loader = DataLoader(
        dataset=dataset,
        batch_size=1,
        shuffle=False,
        num_workers=0,
        pin_memory=False,
        collate_fn=lambda x: x[0],
    )
    # Temporary tracker just to call _get_activate_detections with the right thresholds.
    _tracker = RuntimeTracker(
        model=model,
        sequence_hw=dataset.seq_hw(),
        use_sigmoid=cfg.get("USE_FOCAL_LOSS", False),
        assignment_protocol=cfg.get("ASSIGNMENT_PROTOCOL", "hungarian"),
        miss_tolerance=cfg["MISS_TOLERANCE"],
        det_thresh=cfg["DET_THRESH"],
        newborn_thresh=cfg["NEWBORN_THRESH"],
        id_thresh=cfg["ID_THRESH"],
        area_thresh=cfg.get("AREA_THRESH", 0),
        only_detr=True,
        dtype=dtype,
        max_tracks=cfg.get("MAX_TRACKS", 0),
        spatial_gate=cfg.get("SPATIAL_GATE", False),
        gate_base=cfg.get("GATE_BASE", 0.5),
        gate_per_step=cfg.get("GATE_PER_STEP", 0.2),
    )
    det_cache = []
    with torch.no_grad():
        for image, _ in loader:
            image.tensors = image.tensors.cuda()
            image.mask = image.mask.cuda()
            detr_out = model(frames=image, part="detr")
            scores, categories, boxes, output_embeds = _tracker._get_activate_detections(detr_out)
            det_cache.append((
                scores.cpu(), categories.cpu(), boxes.cpu(), output_embeds.cpu(),
            ))
    return det_cache


def _rows(track_results, ids_list, bboxes_cpu):
    """Per-detection rows with the DETR score, ID-decoder stats (see RuntimeTracker._id_stats)
    and the detection's index in its frame's det_cache entry (the stored embeds file)."""
    det = track_results["score"].float().cpu().tolist()
    # NaN (no trajectory to decode against yet) becomes None, so the rows stay valid JSON
    st = [[None if v != v else v for v in r] for r in track_results["id_stats"].cpu().tolist()]
    idx = track_results["det_idx"].cpu().tolist()
    rows = [
        {"track_id": oid, "bbox": [x, y, x + w, y + h],
         "score": d, "id_score": s[0], "id_top1": s[1], "id_margin": s[2], "det_idx": i}
        for oid, (x, y, w, h), d, s, i in zip(ids_list, bboxes_cpu.tolist(), det, st, idx)
    ]
    if "id_topk" in track_results:  # cfg ID_TOPK > 0 only: [[output id, prob], ...] per row, best first
        for r, tk in zip(rows, track_results["id_topk"].tolist()):
            r["id_topk"] = [[int(a), None if b != b else b] for a, b in tk if a >= 0]
    return rows


def _rink_kwargs(cfg: dict, rink: dict | None) -> dict:
    """RuntimeTracker kwargs for the rink gate / rink anchor from the config keys and this clip's ``rink`` dict."""
    kw = dict(
        rink_gate=bool(cfg.get("RINK_GATE", False)),
        rink_gate_base_m=cfg.get("RINK_GATE_BASE_M", 2.0),
        rink_gate_speed_mps=cfg.get("RINK_GATE_SPEED_MPS", 10.0),
        order_gate=bool(cfg.get("ORDER_GATE", False)),
        order_gate_lambda=float(cfg.get("ORDER_GATE_LAMBDA", 0.6)),
        order_gate_radius=float(cfg.get("ORDER_GATE_RADIUS", 2.0)),
        order_gate_tau=float(cfg.get("ORDER_GATE_TAU", 0.15)),
        order_gate_contact_iou=float(cfg.get("ORDER_GATE_CONTACT_IOU", 0.05)),
        order_gate_margin=float(cfg.get("ORDER_GATE_MARGIN", 0.1)),
        rink_anchor=bool(cfg.get("RINK_ANCHOR", False) or cfg.get("RINK_DIST_BIAS", False)),
        team_cue=bool(cfg.get("TEAM_CUE", False)),
        quarantine=bool(cfg.get("QUARANTINE", False)),
        quarantine_iou=float(cfg.get("QUARANTINE_IOU", 0.3)),
        quarantine_max=int(cfg.get("QUARANTINE_MAX", 30)),
        n_init=int(cfg.get("N_INIT", 1)),
        newborn_max_iou=float(cfg.get("NEWBORN_MAX_IOU", 0.0)),
        id_topk=int(cfg.get("ID_TOPK", 0) or 0),
    )
    if rink is not None:
        kw["rink_fps"] = float(rink["fps"])
        kw["rink_bounds_m"] = tuple(rink["bounds_m"])
    return kw


def _fixed_lag(cfg: dict, runtime_tracker):
    """FixedLagTracker around ``runtime_tracker`` when cfg ``FIXED_LAG`` (frames) > 0, a QuarantineRewriter when cfg
    ``QUARANTINE_REWRITE`` is on (needs ``QUARANTINE``), else None (online, unchanged)."""
    lag = int(cfg.get("FIXED_LAG", 0) or 0)
    la_lag = int(cfg.get("LOOKAHEAD_LAG", 0) or 0)
    if la_lag > 0:
        # Look-ahead decoder (model built with LOOKAHEAD): frame t decided when t + LOOKAHEAD_LAG has arrived.
        if lag > 0 or cfg.get("QUARANTINE_REWRITE", False):
            raise ValueError("LOOKAHEAD_LAG is exclusive with FIXED_LAG and QUARANTINE_REWRITE")
        return LookaheadTracker(
            runtime_tracker, lag=la_lag,
            frame_stride=int(cfg.get("LOOKAHEAD_FRAME_STRIDE", 4)),
            trigger=str(cfg.get("LOOKAHEAD_TRIGGER", "always")),
            trigger_p=float(cfg.get("LOOKAHEAD_TRIGGER_P", 0.99)),
        )
    if cfg.get("QUARANTINE_REWRITE", False):
        if lag > 0:
            raise ValueError("FIXED_LAG and QUARANTINE_REWRITE are exclusive")
        return QuarantineRewriter(runtime_tracker, max_buffer=int(cfg.get("QUARANTINE_REWRITE_MAX", 60)),
                                  link_iou=float(cfg.get("QUARANTINE_LINK_IOU", 0.3)))
    if lag <= 0:
        return None
    return FixedLagTracker(
        runtime_tracker, lag=lag,
        margin=float(cfg.get("FIXED_LAG_MARGIN", 2.0)),
        max_hyps=int(cfg.get("FIXED_LAG_MAX_HYPS", 4)),
        max_branch=int(cfg.get("FIXED_LAG_MAX_BRANCH", 2)),
        near=float(cfg.get("FIXED_LAG_NEAR", 1.0)),
        penalty=float(cfg.get("FIXED_LAG_PENALTY", 0.0)),
        kinds=tuple(cfg.get("FIXED_LAG_KINDS", ("swap", "move", "give"))),
        score=str(cfg.get("FIXED_LAG_SCORE", "own")),
    )


# One entry per run_sequence_from_frames call (a segment) when the rink gate is on,
# so the pipeline can write the clip's gate stats next to its tracks.
RINK_GATE_LOG: list = []


def _record_rink_gate(runtime_tracker, n_frames: int) -> None:
    if getattr(runtime_tracker, "rink_gate", False):
        RINK_GATE_LOG.append({
            "frames": int(n_frames),
            "fps": float(runtime_tracker.rink_fps),
            "rink_stats": dict(runtime_tracker.rink_stats),
            "gate_stats": dict(runtime_tracker.gate_stats),
        })


def _rink_H(rink: dict | None, t: int):
    """This call's t-th frame's image -> rink matrix, or None past the end / without transforms."""
    if rink is None or t >= len(rink["H"]):
        return None
    return rink["H"][t]


def run_sequence_from_frames(
    model, cfg, frames: list, vid_w: int, vid_h: int,
    det_cache: list | None = None,
    rink: dict | None = None,
) -> dict:
    """Run inference on pre-decoded BGR numpy frames. Returns {frame_1indexed: [detections]}.

    ``rink`` feeds the rink-space gate (cfg ``RINK_GATE``) and the rink anchor (cfg ``RINK_ANCHOR``):
    ``{"H": (T, 3, 3) per-frame image px -> rink metres matrices, NaN where a frame has none, "fps": float,
    "bounds_m": (x, y)}``. ``H[t]`` belongs to the t-th frame of this call. Without it the rink gate never
    gates and every rink-anchor token is "no position".

    Drop-in for run_sequence when frames are already in memory — no JPEG I/O.

    Pass ``det_cache`` (a slice of the list returned by ``run_detr_pass``) to skip
    re-running the DETR backbone entirely; only the ID decoder runs per frame.
    """
    dtype_str = cfg.get("INFERENCE_DTYPE", "FP32")
    dtype = torch.float16 if dtype_str == "FP16" else torch.float32
    if (cfg.get("RINK_ANCHOR", False) or cfg.get("RINK_DIST_BIAS", False)) and rink is None:
        logging.getLogger(__name__).warning(
            "RINK_ANCHOR / RINK_DIST_BIAS is on but no rink transforms were given: every token has no position.")

    sequence_hw = (vid_h, vid_w)
    runtime_tracker = RuntimeTracker(
        model=model,
        sequence_hw=sequence_hw,
        use_sigmoid=cfg.get("USE_FOCAL_LOSS", False),
        assignment_protocol=cfg.get("ASSIGNMENT_PROTOCOL", "hungarian"),
        miss_tolerance=cfg["MISS_TOLERANCE"],
        det_thresh=cfg["DET_THRESH"],
        newborn_thresh=cfg["NEWBORN_THRESH"],
        id_thresh=cfg["ID_THRESH"],
        area_thresh=cfg.get("AREA_THRESH", 0),
        only_detr=(cfg.get("INFERENCE_ONLY_DETR", False)
                   if cfg.get("INFERENCE_ONLY_DETR") is not None
                   else cfg.get("ONLY_DETR", False)),
        dtype=dtype,
        max_tracks=cfg.get("MAX_TRACKS", 0),
        spatial_gate=cfg.get("SPATIAL_GATE", False),
        gate_base=cfg.get("GATE_BASE", 0.5),
        gate_per_step=cfg.get("GATE_PER_STEP", 0.2),
        **_rink_kwargs(cfg, rink),
    )

    results = {}
    # Fixed-lag identity decisions (cfg FIXED_LAG > 0; off by default): frame t's tracks come out at t + FIXED_LAG,
    # after the ambiguous assignments up to t were resolved (FixedLagTracker). Same rows, same frame keys.
    lagger = _fixed_lag(cfg, runtime_tracker)
    # Tracklet confirmation (cfg N_INIT > 1): emitted frames are held N_INIT - 1 frames so a dropped tentative track's
    # boxes can be removed; confirmed tracks keep theirs (backfill).
    confirm = ConfirmFilter(runtime_tracker.n_init) if runtime_tracker.n_init > 1 else None

    def _emit(ready, final=False):
        if confirm is not None:
            ready = confirm.push(ready) + (confirm.finish() if final else [])
        for t_done, tr in ready:
            results[t_done + 1] = _rows(tr, tr["id"].tolist(), tr["bbox"].cpu())

    def _log_lag(trk):
        if lagger is not None:
            logging.getLogger(__name__).info("fixed-lag stats (%s): %s", getattr(lagger, "lag", "quarantine"), lagger.stats)
        if trk.quarantine:
            logging.getLogger(__name__).info("quarantine stats: %s", trk.q_stats)
        if trk.n_init > 1 or trk.newborn_max_iou > 0:
            logging.getLogger(__name__).info("confirmation stats (n_init %d, newborn_max_iou %.2f): %s%s", trk.n_init,
                                             trk.newborn_max_iou, trk.n_stats, f", {confirm.stats}" if confirm else "")

    if det_cache is not None:
        # Fast path: DETR already ran, only run ID decoder.
        if cfg.get("TEAM_CUE", False) and not any(len(e) > 4 for e in det_cache):
            logging.getLogger(__name__).warning(
                "TEAM_CUE is on but the det_cache carries no kit descriptors: every token gets the 'missing' vector.")
        for t, entry in enumerate(det_cache):
            scores, categories, boxes, output_embeds = entry[:4]
            det_args = (scores.to("cuda"), categories.to("cuda"), boxes.to("cuda"), output_embeds.to("cuda", dtype=dtype))
            det_kw = dict(rink_H=_rink_H(rink, t), kit=entry[4] if len(entry) > 4 else None)
            if lagger is not None:
                _emit(lagger.update_from_detections(*det_args, **det_kw))
                continue
            runtime_tracker.update_from_detections(*det_args, **det_kw)
            track_results = runtime_tracker.get_track_results()
            if confirm is not None:
                _emit([(t, track_results)])
                continue
            bboxes_cpu = track_results["bbox"].cpu()
            ids_list = track_results["id"].tolist()
            results[t + 1] = _rows(track_results, ids_list, bboxes_cpu)
        if lagger is not None or confirm is not None:
            _emit(lagger.finish() if lagger is not None else [], final=True)
        if lagger is not None:
            runtime_tracker = lagger.tracker
        _log_lag(runtime_tracker)
        if runtime_tracker.spatial_gate or runtime_tracker.rink_gate:
            logging.getLogger(__name__).info("spatial gate stats: %s", runtime_tracker.gate_stats)
        if runtime_tracker.rink_gate:
            logging.getLogger(__name__).info("rink gate stats: %s", runtime_tracker.rink_stats)
        if runtime_tracker.order_gate:
            logging.getLogger(__name__).info("order gate stats: %s", runtime_tracker.order_stats)
        _record_rink_gate(runtime_tracker, len(results))
        return results

    # Normal path: run full model (DETR + ID decoder) per frame.
    dataset = NumpySeqDataset(
        frames=frames,
        vid_w=vid_w,
        vid_h=vid_h,
        max_shorter=cfg.get("INFERENCE_MAX_SHORTER", 800),
        max_longer=cfg.get("INFERENCE_MAX_LONGER", 1536),
        size_divisibility=cfg.get("SIZE_DIVISIBILITY", 0),
        dtype=dtype,
    )
    sequence_loader = DataLoader(
        dataset=dataset,
        batch_size=1,
        shuffle=False,
        num_workers=0,
        pin_memory=True,
        collate_fn=lambda x: x[0],
    )

    for t, (image, _) in enumerate(sequence_loader):
        image.tensors = image.tensors.cuda()
        image.mask = image.mask.cuda()
        if lagger is not None:
            _emit(lagger.update(image=image, rink_H=_rink_H(rink, t), frame_bgr=frames[t] if cfg.get("TEAM_CUE", False) else None))
            continue
        runtime_tracker.update(image=image, rink_H=_rink_H(rink, t), frame_bgr=frames[t] if cfg.get("TEAM_CUE", False) else None)
        track_results = runtime_tracker.get_track_results()
        if confirm is not None:
            _emit([(t, track_results)])
            continue

        bboxes_cpu = track_results["bbox"].cpu()
        ids_list = track_results["id"].tolist()
        results[t + 1] = _rows(track_results, ids_list, bboxes_cpu)

    if lagger is not None or confirm is not None:
        _emit(lagger.finish() if lagger is not None else [], final=True)
    _log_lag(lagger.tracker if lagger is not None else runtime_tracker)
    _record_rink_gate(lagger.tracker if lagger is not None else runtime_tracker, len(results))
    return results


def run_sequence(model, cfg, seq_dir: str, seq_name: str) -> dict:
    """Run inference on one sequence. Returns {frame_1indexed: [detections]}."""
    from configparser import ConfigParser

    ini = ConfigParser()
    ini.read(os.path.join(seq_dir, "seqinfo.ini"))
    seq_info = {
        "name": seq_name,
        "img_dir": os.path.join(seq_dir, ini["Sequence"]["imdir"]),
        "seq_length": int(ini["Sequence"]["seqlength"]),
        "width": int(ini["Sequence"]["imwidth"]),
        "height": int(ini["Sequence"]["imheight"]),
        "ext": ini["Sequence"].get("imext", ".jpg"),
    }

    image_paths = []
    for i in range(1, seq_info["seq_length"] + 1):
        image_paths.append(os.path.join(seq_info["img_dir"], f"{i:08d}{seq_info['ext']}"))

    dtype_str = cfg.get("INFERENCE_DTYPE", "FP32")
    dtype = torch.float16 if dtype_str == "FP16" else torch.float32

    sequence_dataset = SeqDataset(
        seq_info=seq_info,
        image_paths=image_paths,
        max_shorter=cfg.get("INFERENCE_MAX_SHORTER", 800),
        max_longer=cfg.get("INFERENCE_MAX_LONGER", 1536),
        size_divisibility=cfg.get("SIZE_DIVISIBILITY", 0),
        dtype=dtype,
    )
    sequence_loader = DataLoader(
        dataset=sequence_dataset,
        batch_size=1,
        shuffle=False,
        num_workers=2,
        pin_memory=True,
        collate_fn=lambda x: x[0],
    )

    sequence_hw = sequence_dataset.seq_hw()
    runtime_tracker = RuntimeTracker(
        model=model,
        sequence_hw=sequence_hw,
        use_sigmoid=cfg.get("USE_FOCAL_LOSS", False),
        assignment_protocol=cfg.get("ASSIGNMENT_PROTOCOL", "hungarian"),
        miss_tolerance=cfg["MISS_TOLERANCE"],
        det_thresh=cfg["DET_THRESH"],
        newborn_thresh=cfg["NEWBORN_THRESH"],
        id_thresh=cfg["ID_THRESH"],
        area_thresh=cfg.get("AREA_THRESH", 0),
        only_detr=cfg.get("INFERENCE_ONLY_DETR", False) if cfg.get("INFERENCE_ONLY_DETR") is not None else cfg.get("ONLY_DETR", False),
        dtype=dtype,
        max_tracks=cfg.get("MAX_TRACKS", 0),
        spatial_gate=cfg.get("SPATIAL_GATE", False),
        gate_base=cfg.get("GATE_BASE", 0.5),
        gate_per_step=cfg.get("GATE_PER_STEP", 0.2),
    )

    results = {}
    for t, (image, image_path) in enumerate(sequence_loader):
        image.tensors = image.tensors.cuda()
        image.mask = image.mask.cuda()
        runtime_tracker.update(image=image)
        track_results = runtime_tracker.get_track_results()

        bboxes_cpu = track_results["bbox"].cpu()
        ids_list = track_results["id"].tolist()
        frame_dets = _rows(track_results, ids_list, bboxes_cpu)
        results[t + 1] = frame_dets

    return results


def main():
    # Default config: the pool tracker's inference settings (run A, docs/HUDL_OPTIONS.md); the checkpoint must be given.
    config_path = os.environ.get("MOTIP_CONFIG",
        os.path.join(os.path.dirname(os.path.abspath(__file__)), "configs", "eval_stage2_rfdetr_hockey_runA.yaml"))
    checkpoint_path = os.environ.get("MOTIP_CHECKPOINT")
    if not checkpoint_path:
        raise SystemExit("MOTIP server: set MOTIP_CHECKPOINT to the checkpoint to load (e.g. the pool checkpoint_12.pth)")

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    sys.stderr.write(f"MOTIP server: loading model from {checkpoint_path}...\n")
    model, cfg, accelerator = load_model(config_path, checkpoint_path)
    sys.stderr.write("MOTIP server: model loaded.\n")

    # Signal ready
    sys.stdout.write("MOTIP_READY\n")
    sys.stdout.flush()

    # Main loop: read requests from stdin
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue

        try:
            req = json.loads(line)
            seq_dir = req["seq_dir"]
            seq_name = req.get("seq_name", "t3_seq")

            t0 = time.time()
            tracks = run_sequence(model, cfg, seq_dir, seq_name)
            elapsed = time.time() - t0

            resp = {"status": "ok", "tracks": tracks, "elapsed": elapsed}
        except Exception as e:
            resp = {"status": "error", "message": str(e)}

        sys.stdout.write(json.dumps(resp) + "\n")
        sys.stdout.flush()


if __name__ == "__main__":
    main()
