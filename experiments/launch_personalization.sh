#!/usr/bin/env bash
# Personalization fine-tuning coverage:
#   C1 = Few-shot LoRA + WBI
#   C2 = DreamBooth-style full UNet + WBI
#   C3 = Textual Inversion (UNet frozen)
# Uses local SD1.5 (no network needed).
set -euo pipefail

ROOT="/root/autodl-tmp"
PROJECT="$ROOT/watermark2"
LOCAL_MODEL="${RADIO_MODEL_DIR:-$PROJECT/model/stable-diffusion-v1-5-main}"
LOG_ROOT="$ROOT/logs/sota_final/personalization_$(date +%Y-%m-%d_%H-%M-%S)"
mkdir -p "$LOG_ROOT" "$ROOT/.cache/huggingface" "$ROOT/.cache/torch" "$ROOT/tmp"

source /root/miniconda3/etc/profile.d/conda.sh
conda activate "${CONDA_ENV_NAME:-radioactive}"

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export RADIO_MODEL_DIR="$LOCAL_MODEL"
export RADIO_WORK_DIR="$ROOT/runs/personalization_final_v1-5"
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

echo "[INFO] LOCAL_MODEL=$LOCAL_MODEL"
echo "[INFO] CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES"
echo "[INFO] RADIO_WORK_DIR=$RADIO_WORK_DIR"
echo "[INFO] LOG_ROOT=$LOG_ROOT"

python experiments/run_finetuning_coverage.py \
  --caption-file "$PROJECT/annotations/captions_train2017.json" \
  --phases c1 c2 c3 \
  --fewshot-sizes 5 10 30 \
  --beta 5.0 \
  --radio-delta 6.0 \
  --carrier-type residual_multi_masked_sum \
  --n-carriers 4 2>&1 | tee "$LOG_ROOT/personalization.log"

echo "[DONE] Personalization run finished -> $RADIO_WORK_DIR"
