#!/usr/bin/env bash
# Low-WR feasibility frontier: full 3-dataset sweep with proper total_steps=1500.
# Uses final protocol carrier (residual_multi_masked_sum, beta=5, n_carriers=4),
# masked LSR with mnt_weighting=sqrt_inverse_wr, clean_leak_lambda=0.05.
set -euo pipefail

ROOT="/root/autodl-tmp"
PROJECT="$ROOT/watermark2"
DATA_ROOT="${DATA_ROOT:-$ROOT/runs/dwbench_data}"
LOCAL_MODEL="${RADIO_MODEL_DIR:-$PROJECT/model/stable-diffusion-v1-5-main}"
LOG_ROOT="$ROOT/logs/sota_final/lowwr_3ds_$(date +%Y-%m-%d_%H-%M-%S)"
mkdir -p "$LOG_ROOT"

source /root/miniconda3/etc/profile.d/conda.sh
conda activate "${CONDA_ENV_NAME:-radioactive}"

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-1}"
export RADIO_MODEL_DIR="$LOCAL_MODEL"
export RADIO_WORK_DIR="$ROOT/runs/lowwr_final_v2_v1-5"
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

# n_ft x WR grid; smaller n_ft uses higher WR; very low WR only useful for large n_ft.
# Use 3 trials each, total_steps=1500 for proper b_w convergence.
DATASETS="${DATASETS:-pokemon celeba wikiart}"
N_FT_LIST="${N_FT_LIST:-100 300 500 800 2000}"
WR_LIST="${WR_LIST:-1.0 0.5 0.2 0.1 0.05 0.02 0.01}"

for ds in $DATASETS; do
  echo "[INFO] >>> $ds"
  python experiments/run_dwbench_wr_sweep.py \
    --dataset-name "$ds" \
    --image-dir "$DATA_ROOT/$ds/images" \
    --caption-file "$DATA_ROOT/$ds/captions.json" \
    --n-ft $N_FT_LIST \
    --wrs $WR_LIST \
    --trials 3 \
    --n-eval 100 --n-clean 100 \
    --total-steps 1500 \
    --mnt-weighting sqrt_inverse_wr \
    --clean-leak-lambda 0.05 \
    --beta 5.0 \
    --radio-delta 6.0 \
    --carrier-type residual_multi_masked_sum \
    --n-carriers 4 2>&1 | tee "$LOG_ROOT/lowwr_${ds}.log"
done

echo "[DONE] lowwr_final_v2 -> $RADIO_WORK_DIR"
echo "  Run: python experiments/recompute_headline_tpr.py --headline-mode tpr"
echo "       python experiments/build_lowwr_query_frontier.py"
