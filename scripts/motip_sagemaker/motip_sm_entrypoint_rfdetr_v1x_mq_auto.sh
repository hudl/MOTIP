#!/bin/bash
set -euo pipefail
echo "=== v1 crossing fine-tune WITH MOTIP2 priors + rinkdist_fix + mask/depth arm ${MQ_ARM} (RF-DETR, joint) ==="

export LD_LIBRARY_PATH="$(python -c 'import torch, os; print(os.path.join(os.path.dirname(torch.__file__), "lib"))'):"
export FI_EFA_FORK_SAFE=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

python -c "import torch; print('torch', torch.__version__, torch.version.cuda, torch.cuda.is_available(), torch.cuda.device_count())"

# transformers 5.x to match the staged rfdetr 1.3.1 (transformers-5 backbone API); <5 crashed v1x at model build.
pip install --no-cache-dir accelerate wandb einops pyyaml mlflow "transformers==5.16.1" timm "peft==0.20.0"
echo "=== Installing scipy fallback for torch_linear_assignment ==="
python - << PYEOF
import site, pathlib
stub = 'import torch\nimport numpy as np\nfrom scipy.optimize import linear_sum_assignment as _lsa\n\ndef batch_linear_assignment(cost_matrix):\n    cost_np = cost_matrix.detach().cpu().to(torch.float32).numpy()\n    B, R, C = cost_np.shape\n    out = torch.full((B, R), -1, dtype=torch.int64)\n    for i in range(B):\n        rows, cols = _lsa(cost_np[i])\n        out[i, rows] = torch.from_numpy(cols.astype("int64"))\n    return out\n'
sp = pathlib.Path(site.getsitepackages()[0]) / "torch_linear_assignment"
sp.mkdir(exist_ok=True)
(sp / "__init__.py").write_text(stub)
print("torch_linear_assignment scipy stub ->", sp)
PYEOF

echo "=== Compiling Deformable Attention extension ==="
cd models/ops
python setup.py build install
cd ../..
python -c "import MultiScaleDeformableAttention; print('deformable attn OK')"

echo "=== arm: ${MQ_ARM:?MQ_ARM must be set (b|c1|c2|c3|c4)} ==="
ls /opt/ml/input/data
echo "=== Resume checkpoint contents ==="
ls "$SM_CHANNEL_PRETRAIN"

echo "=== Launching v1 crossing fine-tune WITH MOTIP2 priors + rinkdist_fix + mask/depth arm ${MQ_ARM} (RF-DETR, joint) (4x GPU) ==="
# Training crashed with a CUDA OOM at epoch 8-10 in every earlier mq arm (a fresh process finishes the same epoch, so it is process state, not the data).
# Retry in the same job: restart from the newest checkpoint with optimizer + scheduler + epoch restored (up to MQ_MAX_RETRIES times).
run_train() {  # config ckpt resume_flag
  accelerate launch --num_processes=4 train.py \
    --data-root "$SM_CHANNEL_TRAIN" \
    --exp-name rfdetr_v1x_mq_${MQ_ARM} \
    --config-path "$1" \
    --resume-model "$2" \
    --resume-optimizer "$3" \
    --resume-scheduler "$3" \
    --num-workers 12 \
    --prefetch-factor 6 \
    --save-checkpoint-per-epoch 1 \
    --outputs-dir /opt/ml/checkpoints
}
set +e
run_train ./configs/finetune_crossing_rfdetr_v1x_mq_${MQ_ARM}.yaml "$SM_CHANNEL_PRETRAIN/${RESUME_CKPT_NAME:-checkpoint_5.pth}" false
rc=$?
tries=0
while [ $rc -ne 0 ] && [ $tries -lt ${MQ_MAX_RETRIES:-3} ]; do
  tries=$((tries+1))
  last=$(ls /opt/ml/checkpoints/checkpoint_*.pth 2>/dev/null | sed -E 's/.*checkpoint_([0-9]+)\.pth/\1/' | sort -n | tail -1)
  if [ -z "$last" ]; then echo "=== crash before the first checkpoint; no resume possible ==="; break; fi
  if [ "$last" -ge 12 ]; then echo "=== crash after the last epoch's checkpoint; treating as done ==="; rc=0; break; fi
  echo "=== train.py exited $rc; auto-resume $tries from checkpoint_${last}.pth ==="
  nvidia-smi --query-gpu=memory.used --format=csv || true
  sleep 20
  run_train ./configs/finetune_crossing_rfdetr_v1x_mq_${MQ_ARM}_resume.yaml /opt/ml/checkpoints/checkpoint_${last}.pth true
  rc=$?
done
exit $rc
