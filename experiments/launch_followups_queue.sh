#!/usr/bin/env bash
# Follow-up watchdog: wait for ANY GPU to become idle, then dispatch the next
# task in the priority queue. Tasks are sequential per-GPU (one job at a time
# per GPU); jobs are short, so we run them one-at-a-time across the cluster.
#
# Priority queue (highest first):
#   1. quality_full   (~10-20 min/dataset, 3 datasets)
#   2. random_baseline (~1.5h, 1 dataset)
#   3. multiuser_attribution (~4-6h, 1 dataset)
#   4. multi_watermark (~1-2h, 1 dataset)
#   5. adaptive_whitebox (~1h, 1 dataset)
#   6. component_ablation (~6-10h, 1 dataset, 16 variants)
#   7. unrelated_lora_extras (extra 5 LoRAs each ds for tighter open-world FPR)
set -euo pipefail

ROOT="/root/autodl-tmp"
PROJECT="$ROOT/watermark2"
DATA_ROOT="${DATA_ROOT:-$ROOT/runs/dwbench_data}"
LOCAL_MODEL="${RADIO_MODEL_DIR:-$PROJECT/model/stable-diffusion-v1-5-main}"
LOG_ROOT="$ROOT/logs/sota_final/followups_$(date +%Y-%m-%d_%H-%M-%S)"
mkdir -p "$LOG_ROOT"

source /root/miniconda3/etc/profile.d/conda.sh
conda activate "${CONDA_ENV_NAME:-radioactive}"

log() { echo "[$(date '+%H:%M:%S')] $*" | tee -a "$LOG_ROOT/queue.log"; }

gpu_busy() {
  local g="$1"
  local count
  count=$(nvidia-smi --query-compute-apps=gpu_uuid,pid --format=csv,noheader -i "$g" 2>/dev/null | wc -l || echo 0)
  [[ "$count" -gt 0 ]]
}

find_idle() {
  local needed=180 idle=0 found=-1
  while true; do
    for g in 0 2 1; do
      if ! gpu_busy "$g"; then
        idle=$((idle + 30))
        if [[ $idle -ge $needed ]]; then
          if ! gpu_busy "$g"; then
            echo "$g"; return 0
          fi
        fi
      else
        idle=0
      fi
    done
    sleep 30
  done
}

dispatch() {
  local g="$1"; shift
  local name="$1"; shift
  local LOG="$LOG_ROOT/${name}_g${g}.log"
  log "GPU${g}: launching ${name}"
  (
    export CUDA_VISIBLE_DEVICES="$g"
    export RADIO_MODEL_DIR="$LOCAL_MODEL"
    export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
    export HF_HOME="$ROOT/.cache/huggingface" HF_HUB_CACHE="$ROOT/.cache/huggingface/hub"
    export TRANSFORMERS_CACHE="$ROOT/.cache/huggingface/transformers"
    export DIFFUSERS_CACHE="$ROOT/.cache/huggingface/diffusers"
    export TORCH_HOME="$ROOT/.cache/torch" XDG_CACHE_HOME="$ROOT/.cache/xdg" TMPDIR="$ROOT/tmp"
    export PYTHONUNBUFFERED=1 TRANSFORMERS_VERBOSITY=error WANDB_DISABLED=true
    cd "$PROJECT"
    "$@"
  ) >"$LOG" 2>&1
  log "GPU${g}: ${name} finished"
}

task_quality_full() {
  local g; g=$(find_idle); export RADIO_WORK_DIR="$ROOT/runs/quality_full_v1-5"
  mkdir -p "$RADIO_WORK_DIR"
  for ds in celeba pokemon wikiart; do
    # Use lowwr_bisect assets which already contain wm-clean reference if present;
    # else compare against source images via clean_pool.
    CLEAN="$ROOT/runs/lowwr_bisect_v1-5/assets/$ds/clean_pool"
    WM=$(ls -d $ROOT/runs/finetune_wbench_final_v1-5/results/finetune_wbench_attacks/$ds/20*/wm_clean 2>/dev/null | head -n 1)
    if [[ -z "$WM" ]]; then
      WM=$(ls -d $ROOT/runs/finetune_wbench_robust_v1-5/results/finetune_wbench_robust/$ds/20*/wm_clean 2>/dev/null | head -n 1)
    fi
    if [[ -z "$WM" ]]; then
      log "skip quality_full $ds (no wm_clean dir found)"; continue
    fi
    PROMPTS=""
    if [[ -f "$ROOT/runs/lowwr_bisect_v1-5/assets/$ds/train_prompt_pool.json" ]]; then
      PROMPTS="--prompt-file $ROOT/runs/lowwr_bisect_v1-5/assets/$ds/train_prompt_pool.json"
    fi
    dispatch "$g" "quality_${ds}" python experiments/run_quality_full.py \
      --dataset-name "$ds" --clean-dir "$CLEAN" --wm-dir "$WM" \
      --n-images 200 $PROMPTS
  done
}

task_random_baseline() {
  local g; g=$(find_idle); export RADIO_WORK_DIR="$ROOT/runs/random_baseline_v1-5"
  mkdir -p "$RADIO_WORK_DIR"
  dispatch "$g" "random_celeba" python experiments/run_random_baseline.py \
    --dataset-name celeba \
    --image-dir "$DATA_ROOT/celeba/images" \
    --caption-file "$DATA_ROOT/celeba/captions.json" \
    --beta 5.0 --radio-delta 6.0 --total-steps 1500 --low-wr
}

task_multiuser_attribution() {
  local g; g=$(find_idle); export RADIO_WORK_DIR="$ROOT/runs/multiuser_final_v1-5"
  mkdir -p "$RADIO_WORK_DIR"
  for ds in celeba; do
    dispatch "$g" "multiuser_${ds}" python experiments/run_dwbench_multiuser_overlap.py \
      --dataset-name "$ds" \
      --image-dir "$DATA_ROOT/$ds/images" \
      --caption-file "$DATA_ROOT/$ds/captions.json" \
      --scenario multiuser --users 2 5 10 \
      --beta 5.0 --carrier-strategy global_private \
      --use-per-sample-mnt
  done
}

task_multi_watermark() {
  local g; g=$(find_idle); export RADIO_WORK_DIR="$ROOT/runs/multiuser_final_v1-5"
  mkdir -p "$RADIO_WORK_DIR"
  for ds in celeba; do
    dispatch "$g" "overlap_${ds}" python experiments/run_dwbench_multiuser_overlap.py \
      --dataset-name "$ds" \
      --image-dir "$DATA_ROOT/$ds/images" \
      --caption-file "$DATA_ROOT/$ds/captions.json" \
      --scenario overlap --beta 5.0
  done
}

task_adaptive_whitebox() {
  local g; g=$(find_idle); export RADIO_WORK_DIR="$ROOT/runs/adaptive_whitebox_v1-5"
  mkdir -p "$RADIO_WORK_DIR"
  # Reuse the freshest final_protocol audit run for celeba as run-dir.
  RUN_DIR=$(ls -d $ROOT/runs/final_protocol_v1-5/results/dwbench_audit/celeba/lsr/20* 2>/dev/null | head -n 1)
  if [[ -z "$RUN_DIR" ]]; then
    log "skip adaptive_whitebox: no final_protocol celeba run yet"
    return
  fi
  dispatch "$g" "adaptive_celeba" python experiments/run_adaptive_whitebox_attack.py \
    --mode all --run-dir "$RUN_DIR" \
    --output-dir "$RADIO_WORK_DIR/celeba" --n-eval 50 --attack-steps 200 \
    --lpips-budgets 0.02 0.05 0.10 0.20
}

task_component_ablation() {
  local g; g=$(find_idle); export RADIO_WORK_DIR="$ROOT/runs/ablation_v1-5"
  mkdir -p "$RADIO_WORK_DIR"
  dispatch "$g" "ablation_celeba" python experiments/run_component_ablation.py \
    --dataset-name celeba \
    --image-dir "$DATA_ROOT/celeba/images" \
    --caption-file "$DATA_ROOT/celeba/captions.json" \
    --total-steps 1500 --n-eval 100 --n-clean-eval 100
}

main() {
  log "follow-ups queue start; tasks priority: quality, random, multiuser, multiwatermark, adaptive, ablation"
  task_quality_full
  task_random_baseline
  task_multiuser_attribution
  task_multi_watermark
  task_adaptive_whitebox
  task_component_ablation
  log "follow-ups queue complete"
}

main
