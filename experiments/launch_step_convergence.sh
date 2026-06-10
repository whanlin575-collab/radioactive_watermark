#!/usr/bin/env bash
# Step convergence ablation: total_steps in {200, 500, 1000, 2000, 5000} on
# (n_ft=200, WR=1.0) for each dataset. Records AUC/TPR1/TPR5 at each step.
# Plus cross-base sanity check on v1-4 and v2-1-base.
set -euo pipefail

ROOT="/root/autodl-tmp"
PROJECT="$ROOT/watermark2"
DATA_ROOT="${DATA_ROOT:-$ROOT/runs/dwbench_data}"
LOCAL_MODEL="${RADIO_MODEL_DIR:-$PROJECT/model/stable-diffusion-v1-5-main}"
LOG_ROOT="$ROOT/logs/sota_final/step_conv_$(date +%Y-%m-%d_%H-%M-%S)"
mkdir -p "$LOG_ROOT"

source /root/miniconda3/etc/profile.d/conda.sh
conda activate "${CONDA_ENV_NAME:-radioactive}"

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-2}"
export RADIO_MODEL_DIR="$LOCAL_MODEL"
export HF_HOME="$ROOT/.cache/huggingface"
export HF_HUB_CACHE="$ROOT/.cache/huggingface/hub"
export TRANSFORMERS_CACHE="$ROOT/.cache/huggingface/transformers"
export DIFFUSERS_CACHE="$ROOT/.cache/huggingface/diffusers"
export TORCH_HOME="$ROOT/.cache/torch"
export XDG_CACHE_HOME="$ROOT/.cache/xdg"
export TMPDIR="$ROOT/tmp"
export WANDB_DISABLED=true
export PYTHONUNBUFFERED=1
export TRANSFORMERS_VERBOSITY=error
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
cd "$PROJECT"

STEPS_LIST="${STEPS_LIST:-200 500 1000 2000 5000}"
DATASETS="${DATASETS:-celeba pokemon wikiart}"

for ds in $DATASETS; do
  for s in $STEPS_LIST; do
    export RADIO_WORK_DIR="$ROOT/runs/step_conv_v1-5/s${s}"
    mkdir -p "$RADIO_WORK_DIR"
    echo "[INFO] >>> $ds total_steps=$s -> $RADIO_WORK_DIR"
    python experiments/run_dwbench_wr_sweep.py \
      --dataset-name "$ds" \
      --image-dir "$DATA_ROOT/$ds/images" \
      --caption-file "$DATA_ROOT/$ds/captions.json" \
      --n-ft 200 \
      --wrs 1.0 \
      --trials 3 \
      --n-eval 100 --n-clean 100 \
      --total-steps "$s" \
      --mnt-weighting none \
      --clean-leak-lambda 0.0 \
      --beta 5.0 \
      --radio-delta 6.0 \
      --carrier-type residual_multi_masked_sum \
      --n-carriers 4 2>&1 | tee "$LOG_ROOT/step_${ds}_${s}.log"
  done
done

echo "[DONE] step convergence -> $RADIO_WORK_DIR"
