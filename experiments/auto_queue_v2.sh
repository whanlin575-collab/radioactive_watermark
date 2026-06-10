#!/usr/bin/env bash
# Watchdog queue: monitor each GPU. When a GPU is idle, dispatch the next
# pending task. Order:
#   GPU0: personalization -> attack-aware robust (3 ds)
#   GPU2: step convergence -> cross-base (v1.4, v2.1) -> deattack
#   GPU1: lowwr_3ds_v2 (long, no follow-up planned)
#
# Idle = no python process is using that GPU for >60s.
set -euo pipefail

ROOT="/root/autodl-tmp"
PROJECT="$ROOT/watermark2"
QUEUE_LOG="$ROOT/logs/sota_final/queue_$(date +%Y-%m-%d_%H-%M-%S).log"
mkdir -p "$(dirname "$QUEUE_LOG")"

source /root/miniconda3/etc/profile.d/conda.sh
conda activate "${CONDA_ENV_NAME:-radioactive}"

log() { echo "[$(date '+%H:%M:%S')] $*" | tee -a "$QUEUE_LOG"; }

gpu_busy() {
  local g="$1"
  local count
  count=$(nvidia-smi --query-compute-apps=gpu_uuid,pid --format=csv,noheader -i "$g" 2>/dev/null | wc -l || echo 0)
  [[ "$count" -gt 0 ]]
}

wait_idle() {
  local g="$1" needed=180  # require idle for at least 180s to avoid race
  local idle=0
  while true; do
    if gpu_busy "$g"; then
      idle=0
      sleep 30
    else
      idle=$((idle + 30))
      if [[ $idle -ge $needed ]]; then
        return 0
      fi
      sleep 30
    fi
  done
}

# Track which task is running on which GPU. Use an env var so we can resume.
declare -A GPU_TASK_DONE  # 0=pending, 1=done

dispatch_gpu0_robust() {
  log "GPU0: launching attack-aware Robust FineTune-WBench (3 ds)"
  CUDA_VISIBLE_DEVICES=0 nohup bash "$PROJECT/experiments/launch_attack_aware_robust.sh" \
    > "$ROOT/logs/sota_final/wbench_robust_dispatch.log" 2>&1 &
}

dispatch_gpu0_crossbase_v14() {
  log "GPU0: launching cross-base v1.4 main audit"
  CUDA_VISIBLE_DEVICES=0 BASES="v1-4" nohup bash "$PROJECT/experiments/launch_cross_base.sh" \
    > "$ROOT/logs/sota_final/cross_base_v14_dispatch.log" 2>&1 &
}

dispatch_gpu2_crossbase_v21() {
  log "GPU2: launching cross-base v2.1-base main audit"
  CUDA_VISIBLE_DEVICES=2 BASES="v2-1-base" nohup bash "$PROJECT/experiments/launch_cross_base.sh" \
    > "$ROOT/logs/sota_final/cross_base_v21_dispatch.log" 2>&1 &
}

manage_gpu0() {
  log "GPU0: waiting for personalization to finish, then attack-aware robust..."
  wait_idle 0
  dispatch_gpu0_robust
  log "GPU0: waiting for robust to finish, then cross-base v1.4..."
  wait_idle 0
  dispatch_gpu0_crossbase_v14
}

manage_gpu2() {
  log "GPU2: waiting for step convergence to finish, then cross-base v2.1-base..."
  wait_idle 2
  dispatch_gpu2_crossbase_v21
}

main() {
  log "watchdog v3 start"
  manage_gpu0 &
  pid0=$!
  manage_gpu2 &
  pid2=$!
  log "spawned manage_gpu0 pid=$pid0, manage_gpu2 pid=$pid2"
  wait $pid0 $pid2
  log "all queued tasks dispatched. monitor logs/sota_final/ for progress."
}

main
