#!/usr/bin/env bash
# Cross-base-model main audit: SD 1.4 and SD 2.1-base on 3 datasets.
set -euo pipefail

ROOT="/root/autodl-tmp"
PROJECT="$ROOT/watermark2"
DATA_ROOT="${DATA_ROOT:-$ROOT/runs/dwbench_data}"
LOG_ROOT="$ROOT/logs/sota_final/cross_base_$(date +%Y-%m-%d_%H-%M-%S)"
mkdir -p "$LOG_ROOT"

source /root/miniconda3/etc/profile.d/conda.sh
conda activate "${CONDA_ENV_NAME:-radioactive}"

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-2}"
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

declare -A BASE_DIRS
BASE_DIRS["v1-4"]="$PROJECT/model/stable-diffusion-v1-4"
BASE_DIRS["v2-1-base"]="$PROJECT/model/stable-diffusion-2-1-base"

BASES="${BASES:-v1-4 v2-1-base}"
DATASETS="${DATASETS:-celeba pokemon wikiart}"

for base in $BASES; do
  MODEL_DIR="${BASE_DIRS[$base]}"
  if [[ ! -d "$MODEL_DIR/vae" ]]; then
    echo "[SKIP] missing $MODEL_DIR"; continue
  fi
  export RADIO_MODEL_DIR="$MODEL_DIR"
  export RADIO_WORK_DIR="$ROOT/runs/cross_base_${base}"
  mkdir -p "$RADIO_WORK_DIR"
  for ds in $DATASETS; do
    echo "[INFO] >>> $base on $ds"
    python experiments/run_dwbench_dataset_audit.py \
      --method lsr \
      --dataset-name "$ds" \
      --image-dir "$DATA_ROOT/$ds/images" \
      --caption-file "$DATA_ROOT/$ds/captions.json" \
      --n-train 200 --n-eval 100 --n-clean 100 \
      --lora-epochs 60 \
      --beta 5.0 --radio-delta 6.0 \
      --carrier-type residual_multi_masked_sum --n-carriers 4 \
      2>&1 | tee "$LOG_ROOT/${base}_${ds}.log"
  done
done

echo "[DONE] cross-base -> /root/autodl-tmp/runs/cross_base_*"
