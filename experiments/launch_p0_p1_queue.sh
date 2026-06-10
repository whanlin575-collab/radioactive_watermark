#!/usr/bin/env bash
# P0/P1 follow-up queue launcher.
# Spawns DeAttack-lite + unrelated-LoRA training on whichever GPU becomes
# idle next (after personalization / step-conv / lowwr_bisect finish).
# Independent of auto_queue_v2.sh which handles attack-aware-robust + cross-base.
set -euo pipefail

ROOT="/root/autodl-tmp"
PROJECT="$ROOT/watermark2"
DATA_ROOT="${DATA_ROOT:-$ROOT/runs/dwbench_data}"
LOCAL_MODEL="${RADIO_MODEL_DIR:-$PROJECT/model/stable-diffusion-v1-5-main}"
LOG_ROOT="$ROOT/logs/sota_final/p0p1_$(date +%Y-%m-%d_%H-%M-%S)"
mkdir -p "$LOG_ROOT"

source /root/miniconda3/etc/profile.d/conda.sh
conda activate "${CONDA_ENV_NAME:-radioactive}"

log() { echo "[$(date '+%H:%M:%S')] $*" | tee -a "$LOG_ROOT/p0p1.log"; }

gpu_busy() {
  local g="$1"
  local count
  count=$(nvidia-smi --query-compute-apps=gpu_uuid,pid --format=csv,noheader -i "$g" 2>/dev/null | wc -l || echo 0)
  [[ "$count" -gt 0 ]]
}

wait_idle() {
  local g="$1" needed=180 idle=0
  while true; do
    if gpu_busy "$g"; then
      idle=0
      sleep 30
    else
      idle=$((idle + 30))
      if [[ $idle -ge $needed ]]; then return 0; fi
      sleep 30
    fi
  done
}

run_deattack_lite_on() {
  local g="$1"
  local LOG="$LOG_ROOT/deattack_g${g}.log"
  log "GPU${g}: launching DeAttack-lite (3 ds)"
  (
    export CUDA_VISIBLE_DEVICES="$g"
    export RADIO_MODEL_DIR="$LOCAL_MODEL"
    export RADIO_WORK_DIR="$ROOT/runs/deattack_lite_v1-5"
    export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
    export HF_HOME="$ROOT/.cache/huggingface" HF_HUB_CACHE="$ROOT/.cache/huggingface/hub"
    export TRANSFORMERS_CACHE="$ROOT/.cache/huggingface/transformers"
    export DIFFUSERS_CACHE="$ROOT/.cache/huggingface/diffusers"
    export TORCH_HOME="$ROOT/.cache/torch" XDG_CACHE_HOME="$ROOT/.cache/xdg" TMPDIR="$ROOT/tmp"
    mkdir -p "$RADIO_WORK_DIR"
    cd "$PROJECT"
    for ds in celeba pokemon wikiart; do
      python experiments/run_deattack_lite.py \
        --dataset-name "$ds" \
        --image-dir "$DATA_ROOT/$ds/images" \
        --caption-file "$DATA_ROOT/$ds/captions.json" \
        --beta 5.0 --radio-delta 6.0 \
        --carrier-type residual_multi_masked_sum --n-carriers 4 \
        --lora-epochs 60 \
        --routes pretrain_pixel pretrain_latent pretrain_combo posthoc_combo
    done
  ) >"$LOG" 2>&1 &
}

run_unrelated_loras_on() {
  local g="$1"
  local LOG="$LOG_ROOT/unrelated_g${g}.log"
  log "GPU${g}: training unrelated LoRAs (3 ds, 5 each)"
  (
    export CUDA_VISIBLE_DEVICES="$g"
    export RADIO_MODEL_DIR="$LOCAL_MODEL"
    export RADIO_WORK_DIR="$ROOT/runs/lowwr_bisect_v1-5"
    export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
    export HF_HOME="$ROOT/.cache/huggingface" HF_HUB_CACHE="$ROOT/.cache/huggingface/hub"
    export TRANSFORMERS_CACHE="$ROOT/.cache/huggingface/transformers"
    export DIFFUSERS_CACHE="$ROOT/.cache/huggingface/diffusers"
    export TORCH_HOME="$ROOT/.cache/torch" XDG_CACHE_HOME="$ROOT/.cache/xdg" TMPDIR="$ROOT/tmp"
    mkdir -p "$RADIO_WORK_DIR"
    cd "$PROJECT"
    for ds in celeba pokemon wikiart; do
      python experiments/run_unrelated_loras.py \
        --dataset-name "$ds" \
        --image-dir "$DATA_ROOT/$ds/images" \
        --caption-file "$DATA_ROOT/$ds/captions.json" \
        --n-loras 5 --n-train 80 --lora-epochs 15 --n-gen 100
    done
    python experiments/run_openworld_lora_fpr.py
  ) >"$LOG" 2>&1 &
}

main() {
  log "P0/P1 queue start"
  log "waiting for ANY of GPU0/2/1 to free for unrelated-LoRA training..."
  while true; do
    for g in 0 2 1; do
      if ! gpu_busy "$g"; then
        sleep 60
        if ! gpu_busy "$g"; then
          run_unrelated_loras_on "$g"
          UNREL_GPU=$g
          break 2
        fi
      fi
    done
    sleep 60
  done
  wait
  log "unrelated LoRA finished, queueing DeAttack-lite"
  while true; do
    for g in 0 2 1; do
      if ! gpu_busy "$g"; then
        sleep 60
        if ! gpu_busy "$g"; then
          run_deattack_lite_on "$g"
          DEATTACK_GPU=$g
          break 2
        fi
      fi
    done
    sleep 60
  done
  wait
  log "all P0 follow-up tasks done"
}

main
