# Hudl options (motip 0.2.0)

Every option Hudl added to MOTIP is a config key. This page lists them all, with the code default (what you get when a
config does not set the key) and the value the **pool** recipe uses.

- **Pool training** = `configs/finetune_crossing_rfdetr_v1x_mq_pool.yaml` (and `_resume`), the recipe of the shipped pool
  checkpoint `motip-hockey-rfdetr-v1x-mq-pool-2026-12-04` (epoch 12). Launch: `scripts/motip_sagemaker/submit_motip_sagemaker.py`,
  stage `rfdetr-v1x-mq-pool` (`motip_sm_entrypoint_rfdetr_v1x_mq_auto.sh`).
- **Pool inference** = `configs/eval_stage2_rfdetr_hockey_runA.yaml`, plus the keys aml-ice-hockey's `tracker=motip_pool`
  sets at run time (`cfg_overrides`: `RINK_GATE`, `RINK_GATE_BASE_M`, `RINK_GATE_SPEED_MPS`, `RINK_DIST_BIAS`, `N_INIT`).
- **Experimental** options are off unless a config sets them, and nothing in the pool recipe sets them. An experimental
  module is imported only when its switch is on, except `models/lookahead_tracker.py` and `models/order_gate.py`
  (imported always, idle unless switched on).

## Defaults

The entry points default to the pool: `train.py --config-path` is the pool training config, `submit_motip_sagemaker.py`
with no stage submits `rfdetr-v1x-mq-pool`, and `motip_server.py` run on its own loads the run A config (set
`MOTIP_CHECKPOINT`). The option keys themselves keep their off defaults, so configs that do not set them (other
experiments, the earlier pipeline model) build and run as before.

## Pool recipe: training

| Key | Default | Pool | What it does |
|---|---|---|---|
| `RINK_DIST_BIAS` | off | **on** | ID-decoder attention bias from the rink distance (metres) between tokens' feet (`models/motip/rink_dist_bias.py`). Reads each detection's feet in rink metres from the rink sidecar (`data/rink.py`). |
| `RINK_DIST_BIAS_SELF_ATTN` | on | on | Also bias the self-attention between same-frame tokens. |
| `RINK_DIST_BIAS_KNOTS_M` | built-in | built-in | Distance knots (m) of the bias table. |
| `LR_RINK_DIST_BIAS_SCALE` | 1.0 | **100.0** | LR multiplier of the bias table. |
| `SPATIAL_ANCHOR` | off | **on** | Adds each token's box position (RF-DETR's `ref_point_head` encoding) to the ID decoder (`models/motip/motip.py`). |
| `SPATIAL_ANCHOR_SCALE_INIT` | none | 0.0 | Initial scale of the anchor term (0 = starts as the model without it). |
| `LR_ANCHOR_SCALE` | 1.0 | **100.0** | LR multiplier of the anchor scale. |
| `ID_LOSS_SPATIAL` | off | **on** | MOTIP2 spatial ID loss: the expected box distance (L1 + GIoU) of the identity the decoder chooses (`models/motip/id_criterion.py`). |
| `ID_LOSS_L1_WEIGHT`, `ID_LOSS_GIOU_WEIGHT` | 5.0, 2.0 | 5.0, 2.0 | Weights of that loss. |
| `AUG_TRAJECTORY_SWITCH_MODE` | `uniform` | **`spatial`** | Trajectory ID-switch augmentation picks switch partners by distance instead of uniformly (`data/transforms.py`; stats in `utils/switch_stats.py`). |
| `AUG_TRAJECTORY_SWITCH_SIGMA` | 0.5 | 0.5 | Distance scale of the spatial switch. |
| `AUG_TRAJECTORY_SWITCH_PROB` | 0.0 | 1.0 | Probability of a switch per clip. |
| `AUG_TRAJECTORY_SWITCH_PROB_SCHEDULE` | none | none | Optional per-epoch schedule of that probability. |
| `SAMPLE_MANIFEST` | none | **`manifests/cu50.json`** | Train on the windows a manifest lists, weighted (`data/manifest_sampler.py`): pool = 50% crossing-event windows, 50% uniform. Relative to `--data-root`. |
| `SAMPLE_MANIFEST_SAMPLES` | manifest's | 5721 | Windows per epoch. |
| `SAMPLE_SHORT_SEQUENCES`, `SAMPLE_STRIDE` | `drop`, 1 | defaults | Sequences shorter than a window: `drop` them or keep them `whole` (needs `BATCH_SIZE: 1`); window stride. |
| `RESUME_STATES` | on | off (`_resume`: on) | Restore epoch / step with the checkpoint; the `_resume` config is the in-job crash retry. |
| `LR_MIN_RATIO` | 0.01 | default | Floor of the cosine LR schedule (`LR_SCHEDULER: cosine`), as a fraction of the base LR. |

## Pool recipe: inference

| Key | Default | Pool | What it does |
|---|---|---|---|
| `RINK_GATE` | off | **on** (set by the pipeline) | No (detection, track) match whose feet are further apart than `RINK_GATE_BASE_M + RINK_GATE_SPEED_MPS · dt` on the ice (`models/runtime_tracker.py`). Each segment's counters go to `motip_server.RINK_GATE_LOG`. |
| `RINK_GATE_BASE_M`, `RINK_GATE_SPEED_MPS` | 2.0, 10.0 | 2.0, 10.0 | Gate radius. |
| `N_INIT` | 1 | **2** (set by the pipeline) | A newborn track is tentative until matched in `N_INIT` consecutive frames; dropped tentatives are back-filled out. |
| `RINK_DIST_BIAS`, `SPATIAL_ANCHOR` | off | **on** | As in training; the checkpoint has the weights. |

## Experimental (off by default, not used by the pool)

| Key | Default | What it does |
|---|---|---|
| `RINK_ANCHOR` (+ `RINK_ANCHOR_*`, `LR_RINK_ANCHOR_*`) | off | Sinusoidal encoding of each token's feet position in rink metres, added to the ID decoder (`models/motip/rink_anchor.py`). |
| `FEET_Y_BIAS` (+ `FEET_Y_BIAS_*`, `LR_FEET_Y_BIAS_SCALE`) | off | Front / behind attention bias from signed feet-y offsets (`models/motip/feet_y_bias.py`). |
| `ID_EMBED_LOSS` (+ `ID_EMBED_*`) | off | Hard-negative identity loss on the detector's embeddings (`models/motip/id_embed_loss.py`). `ID_EMBED_TEAM`, `ID_EMBED_QUALITY`, `ID_EMBED_MODE: fdta` are variants of it. |
| `ORDER_LOSS` (+ `ORDER_*`) | off | Depth-order loss between overlapping players (`id_embed_loss.py`). |
| `AUG_DET_DROP` (+ `AUG_DET_DROP_*`) | off | Drops detector tokens during training the way inference misses them (`models/motip/det_drop.py`). |
| `AUG_TRAJECTORY_CONTAMINATE_PROB` (+ `_IOU`, `_MAX_LEN`) | 0.0 | Crossing contamination: a run of a player's history tokens is built from an overlapping player's boxes. |
| `TIME_UNIT` | `step` | ID-label time index in steps (MOTIP's) or real frame offsets. |
| `PRIOR_QUERIES` (+ `PRIOR_QUERIES_*`) | off | Previous frame's confident boxes seed decoder queries (`models/motip/prior_queries.py`). Needs `DETR_TWO_STAGE` and `RFDETR_BBOX_REPARAM`. |
| `SPATIAL_ADAPTER` (+ `SPATIAL_ADAPTER_*`, `DEPTH_DIR`) | off | Depth branch and decoder depth cross-attention (`models/motip/spatial_adapter.py`, depth labels `data/depth.py`). |
| `TEMPORAL_ADAPTER` (+ `TEMPORAL_ADAPTER_*`, `LR_TEMPORAL_*`) | off | Causal transformer over each track's embedding history (`models/motip/temporal_adapter.py`). |
| `TEAM_CUE` (+ `TEAM_CUE_*`, `KIT_STATS_PATH`, `LR_TEAM_CUE_SCALE`) | off | Kit-appearance descriptor per token (`models/motip/team_cue.py`, `utils/kit_feature.py`). |
| `VIS_SIDECAR_DIR` | none | Mask / visibility labels for `ID_EMBED_QUALITY` / `ORDER_LOSS`. |
| `DETR_CACHE_DIR` (+ `DETR_CACHE_FLIP`, `DETR_CACHE_MAX_OPEN`), `DETR_FREEZE` | none, off | Train the ID decoder on cached frozen-detector outputs (`utils/detr_cache.py`). |
| `LOOKAHEAD` (+ `LOOKAHEAD_*`, `LR_LOOKAHEAD_SCALE`) | off | Look-ahead ID decoder and its inference wrapper (`models/motip/lookahead.py`, `models/lookahead_tracker.py`). |
| `SPATIAL_GATE` (+ `GATE_BASE`, `GATE_PER_STEP`) | off | Image-space version of the rink gate. |
| `ORDER_GATE` (+ `ORDER_GATE_*`) | off | Inference: a detection in contact cannot take the ID of a track whose depth order it reverses (`models/order_gate.py`). |
| `FIXED_LAG` (+ `FIXED_LAG_*`) | 0 | Inference: keep ambiguous assignments as hypotheses for `FIXED_LAG` frames. |
| `QUARANTINE` (+ `QUARANTINE_*`) | off | Inference: hold entangled frames and rewrite them. |
| `NEWBORN_MAX_IOU` | 0.0 | Inference: no new track on a box overlapping an existing one by more than this. |
| `ID_TOPK` | 0 | Inference: also output the top-k IDs and their probabilities per box. |
