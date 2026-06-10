#!/usr/bin/env bash
# Once all experiments finish, run this to regenerate every paper-ready
# table/figure from the latest data.
set -euo pipefail
ROOT="/root/autodl-tmp"
PROJECT="$ROOT/watermark2"
source /root/miniconda3/etc/profile.d/conda.sh
conda activate "${CONDA_ENV_NAME:-radioactive}"

export RADIO_WORK_DIR="${RADIO_WORK_DIR:-$ROOT/runs/final_protocol_v1-5}"
export HF_HOME="$ROOT/.cache/huggingface" HF_HUB_CACHE="$ROOT/.cache/huggingface/hub"
export TRANSFORMERS_CACHE="$ROOT/.cache/huggingface/transformers"
export DIFFUSERS_CACHE="$ROOT/.cache/huggingface/diffusers"
export TORCH_HOME="$ROOT/.cache/torch" XDG_CACHE_HOME="$ROOT/.cache/xdg" TMPDIR="$ROOT/tmp"
export WANDB_DISABLED=true PYTHONUNBUFFERED=1 TRANSFORMERS_VERBOSITY=error

cd "$PROJECT"

echo "[finalize] step 1: cross-trial null + n_query bootstrap"
python experiments/recompute_headline_tpr.py --query-budgets 50 100 200 \
  --bootstrap "${BOOTSTRAP:-1000}" --headline-mode tpr

echo "[finalize] step 2: lowwr_query_frontier table"
python experiments/build_lowwr_query_frontier.py

echo "[finalize] step 3: lowwr_bisect frontier table + fig04_v2"
python experiments/build_lowwr_bisect_frontier.py
python experiments/generate_fig04_v2.py

echo "[finalize] step 4: opening_snapshot core tables"
python experiments/generate_opening_snapshot.py

echo "[finalize] step 5: opening figures + fig09 v2"
python experiments/generate_opening_figures.py
python experiments/generate_fig09_v2.py
python experiments/generate_fig09_v2.py --metric tpr_at_fpr_001 --metric-label "TPR@1%FPR" --tag fig09_v2_low_wr_boundary_tpr1
python experiments/generate_fig09_v2.py --metric auc --metric-label "AUC" --tag fig09_v2_low_wr_boundary_auc

echo "[finalize] step 6: DWBench / FineTune-WBench Acc alignment"
python experiments/build_dwbench_alignment_table.py

echo "[finalize] step 7: VSR5 + multiuser attribution + personalization"
python experiments/build_vsr5_main_audit.py
python experiments/build_multiuser_attribution.py
python experiments/build_personalization_table.py

echo "[finalize] step 8: step convergence figure"
python experiments/build_step_convergence_figure.py || echo "(skipped, no step_conv data)"

echo "[finalize] DONE"
