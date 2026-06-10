#!/usr/bin/env bash
# Attack-aware FineTune-WBench protocol: ONE robust LoRA per dataset trained
# on attack-augmented watermarked images, evaluated against 8 attacks.
set -euo pipefail

ROOT="/root/autodl-tmp"
PROJECT="$ROOT/watermark2"
DATA_ROOT="${DATA_ROOT:-$ROOT/runs/dwbench_data}"
LOCAL_MODEL="${RADIO_MODEL_DIR:-$PROJECT/model/stable-diffusion-v1-5-main}"
LOG_ROOT="$ROOT/logs/sota_final/wbench_robust_$(date +%Y-%m-%d_%H-%M-%S)"
mkdir -p "$LOG_ROOT"

source /root/miniconda3/etc/profile.d/conda.sh
conda activate "${CONDA_ENV_NAME:-radioactive}"

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export RADIO_MODEL_DIR="$LOCAL_MODEL"
export RADIO_WORK_DIR="$ROOT/runs/finetune_wbench_robust_v1-5"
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
mkdir -p "$RADIO_WORK_DIR"
cd "$PROJECT"

DATASETS="${DATASETS:-celeba pokemon wikiart}"
KEEP_CLEAN="${KEEP_CLEAN_PROB:-0.4}"

for ds in $DATASETS; do
  echo "[INFO] >>> attack-aware robust on $ds"
  python experiments/run_finetune_wbench_robust.py \
    --dataset-name "$ds" \
    --image-dir "$DATA_ROOT/$ds/images" \
    --caption-file "$DATA_ROOT/$ds/captions.json" \
    --beta 5.0 --radio-delta 6.0 \
    --carrier-type residual_multi_masked_sum --n-carriers 4 \
    --lora-epochs 60 \
    --keep-clean-prob "$KEEP_CLEAN" 2>&1 | tee "$LOG_ROOT/wbench_robust_${ds}.log"
done

echo "[DONE] attack-aware robust -> $RADIO_WORK_DIR"
