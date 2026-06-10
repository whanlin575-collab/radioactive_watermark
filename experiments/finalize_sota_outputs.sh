#!/usr/bin/env bash
set -euo pipefail

ROOT="/root/autodl-tmp"
PROJECT="$ROOT/watermark2"

source /root/miniconda3/etc/profile.d/conda.sh
conda activate "${CONDA_ENV_NAME:-radioactive}"

export RADIO_WORK_DIR="${RADIO_WORK_DIR:-$ROOT/runs/final_protocol_v1-5}"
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

cd "$PROJECT"
python experiments/recompute_headline_tpr.py --query-budgets 50 100 200 --bootstrap "${BOOTSTRAP:-1000}" --headline-mode tpr
python experiments/build_lowwr_query_frontier.py
python experiments/generate_opening_snapshot.py
python experiments/generate_opening_figures.py
