#!/usr/bin/env bash
# Low-WR feasibility frontier via bisection (3 datasets).
# Pipeline:
#   Step 1 prepare_lowwr_assets.py per dataset (one-shot, minutes)
#   Step 2 run_lowwr_bisect.py per dataset (hours, ASHA-style early stop)
#   Step 3 build_lowwr_bisect_frontier.py + generate_fig04_v2.py (seconds)
set -euo pipefail

ROOT="/root/autodl-tmp"
PROJECT="$ROOT/watermark2"
DATA_ROOT="${DATA_ROOT:-$ROOT/runs/dwbench_data}"
LOCAL_MODEL="${RADIO_MODEL_DIR:-$PROJECT/model/stable-diffusion-v1-5-main}"
LOG_ROOT="$ROOT/logs/sota_final/lowwr_bisect_$(date +%Y-%m-%d_%H-%M-%S)"
mkdir -p "$LOG_ROOT"

source /root/miniconda3/etc/profile.d/conda.sh
conda activate "${CONDA_ENV_NAME:-radioactive}"

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-1}"
export RADIO_MODEL_DIR="$LOCAL_MODEL"
export RADIO_WORK_DIR="$ROOT/runs/lowwr_bisect_v1-5"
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

DATASETS="${DATASETS:-pokemon celeba wikiart}"
N_FT_LIST="${N_FT_LIST:-100 300 500 800 2000}"
TRIALS="${TRIALS:-5}"
TOTAL_STEPS="${TOTAL_STEPS:-1500}"
N_EVAL="${N_EVAL:-200}"
TPR5="${TPR5:-0.95}"

# Step 1: assets (resumable; skips if already cached)
for ds in $DATASETS; do
  echo "[INFO] >>> prep assets for $ds"
  python experiments/prepare_lowwr_assets.py \
    --dataset-name "$ds" \
    --image-dir "$DATA_ROOT/$ds/images" \
    --caption-file "$DATA_ROOT/$ds/captions.json" \
    --n-clean 200 \
    --n-source 300 \
    --carrier-type residual_multi_masked_sum \
    --n-carriers 4 2>&1 | tee "$LOG_ROOT/asset_${ds}.log"
done

# Step 2: bisection per dataset
for ds in $DATASETS; do
  echo "[INFO] >>> bisect on $ds"
  python experiments/run_lowwr_bisect.py \
    --dataset-name "$ds" \
    --asset-dir "$RADIO_WORK_DIR/assets/$ds" \
    --n-ft-list $N_FT_LIST \
    --trials "$TRIALS" \
    --n-eval "$N_EVAL" \
    --n-clean-eval 200 \
    --total-steps "$TOTAL_STEPS" \
    --tpr5-target "$TPR5" \
    --beta 5.0 --radio-delta 6.0 \
    --mnt-weighting sqrt_inverse_wr \
    --clean-leak-lambda 0.05 2>&1 | tee "$LOG_ROOT/bisect_${ds}.log"
done

# Step 3: aggregate + plot
echo "[INFO] >>> aggregate frontier"
python experiments/build_lowwr_bisect_frontier.py \
  --bisect-root "$RADIO_WORK_DIR/results/lowwr_bisect" \
  --datasets $DATASETS 2>&1 | tee "$LOG_ROOT/aggregate.log"
python experiments/generate_fig04_v2.py 2>&1 | tee "$LOG_ROOT/figure.log"

echo "[DONE] lowwr bisection -> $RADIO_WORK_DIR"
