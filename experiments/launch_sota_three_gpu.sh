#!/usr/bin/env bash
set -euo pipefail

# Launch the final SOTA training-data provenance suite on three AutoDL GPUs.
# All cache/output paths stay on /root/autodl-tmp to protect the small system disk.

ROOT="/root/autodl-tmp"
PROJECT="$ROOT/watermark2"
DATA_ROOT="${DATA_ROOT:-$ROOT/runs/dwbench_data}"
CAPTION_COCO="${CAPTION_COCO:-$PROJECT/annotations/captions_train2017.json}"
LOG_ROOT="$ROOT/logs/sota_final/$(date +%Y-%m-%d_%H-%M-%S)"
mkdir -p "$LOG_ROOT" "$ROOT/.cache/huggingface" "$ROOT/.cache/torch" "$ROOT/tmp"

source /root/miniconda3/etc/profile.d/conda.sh
conda activate "${CONDA_ENV_NAME:-radioactive}"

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

COMMON_METHOD_ARGS=(
  --beta "${BETA:-5.0}"
  --radio-delta "${RADIO_DELTA:-6.0}"
  --carrier-type "${CARRIER_TYPE:-residual_multi_masked_sum}"
  --n-carriers "${N_CARRIERS:-4}"
)

run_gpu0() {
  export CUDA_VISIBLE_DEVICES=0
  export RADIO_WORK_DIR="$ROOT/runs/optuna_final_v1-5"
  mkdir -p "$RADIO_WORK_DIR"
  cd "$PROJECT"
  for ds in celeba pokemon wikiart; do
    python experiments/run_optuna_sota_search.py \
      --dataset-name "$ds" \
      --image-dir "$DATA_ROOT/$ds/images" \
      --caption-file "$DATA_ROOT/$ds/captions.json" \
      --n-trials "${OPTUNA_TRIALS:-24}" \
      --n-images "${OPTUNA_IMAGES:-80}"
  done
}

run_gpu1() {
  export CUDA_VISIBLE_DEVICES=1
  export RADIO_WORK_DIR="$ROOT/runs/final_protocol_v1-5"
  mkdir -p "$RADIO_WORK_DIR"
  cd "$PROJECT"
  for ds in wikiart celeba pokemon; do
    python experiments/run_dwbench_dataset_audit.py \
      --method lsr \
      --dataset-name "$ds" \
      --image-dir "$DATA_ROOT/$ds/images" \
      --caption-file "$DATA_ROOT/$ds/captions.json" \
      --n-train 200 --n-eval 100 --n-clean 100 \
      --lora-epochs "${MAIN_LORA_EPOCHS:-60}" \
      "${COMMON_METHOD_ARGS[@]}"
  done

  export RADIO_WORK_DIR="$ROOT/runs/lowwr_final_v1-5"
  mkdir -p "$RADIO_WORK_DIR"
  for ds in wikiart celeba; do
    python experiments/run_dwbench_wr_sweep.py \
      --dataset-name "$ds" \
      --image-dir "$DATA_ROOT/$ds/images" \
      --caption-file "$DATA_ROOT/$ds/captions.json" \
      --n-ft 100 300 500 800 2000 5000 \
      --wrs 1.0 0.5 0.2 0.1 0.05 0.02 0.01 0.005 \
      --trials "${LOWWR_TRIALS:-3}" \
      --n-eval 100 --n-clean 100 --total-steps "${LOWWR_STEPS:-800}" \
      --mnt-weighting sqrt_inverse_wr --clean-leak-lambda 0.05 \
      "${COMMON_METHOD_ARGS[@]}"
  done
  python experiments/recompute_headline_tpr.py --query-budgets 50 100 200 --bootstrap 1000 --headline-mode tpr
  python experiments/build_lowwr_query_frontier.py
}

run_gpu2() {
  export CUDA_VISIBLE_DEVICES=2
  export RADIO_WORK_DIR="$ROOT/runs/finetune_wbench_final_v1-5"
  mkdir -p "$RADIO_WORK_DIR"
  cd "$PROJECT"
  for ds in celeba pokemon wikiart; do
    attacks=(jpeg50 jpeg75 noise002 noise005 blur2 blur5 vae vae2x)
    python experiments/run_finetune_wbench_attacks.py \
      --dataset-name "$ds" \
      --image-dir "$DATA_ROOT/$ds/images" \
      --caption-file "$DATA_ROOT/$ds/captions.json" \
      --attacks "${attacks[@]}" \
      "${COMMON_METHOD_ARGS[@]}"
  done

  export RADIO_WORK_DIR="$ROOT/runs/personalization_final_v1-5"
  mkdir -p "$RADIO_WORK_DIR"
  python experiments/run_finetuning_coverage.py \
    --caption-file "$CAPTION_COCO" \
    --phases c1 c2 c3 \
    --fewshot-sizes 5 10 30 \
    "${COMMON_METHOD_ARGS[@]}"
}

run_gpu0 >"$LOG_ROOT/gpu0_optuna.log" 2>&1 &
pid0=$!
run_gpu1 >"$LOG_ROOT/gpu1_audit_frontier.log" 2>&1 &
pid1=$!
run_gpu2 >"$LOG_ROOT/gpu2_wbench_personalization.log" 2>&1 &
pid2=$!

echo "Launched SOTA suite:"
echo "  GPU0 pid=$pid0 log=$LOG_ROOT/gpu0_optuna.log"
echo "  GPU1 pid=$pid1 log=$LOG_ROOT/gpu1_audit_frontier.log"
echo "  GPU2 pid=$pid2 log=$LOG_ROOT/gpu2_wbench_personalization.log"
echo "After completion run:"
echo "  RADIO_WORK_DIR=$ROOT/runs/final_protocol_v1-5 python $PROJECT/experiments/generate_opening_snapshot.py"
echo "  python $PROJECT/experiments/recompute_headline_tpr.py --headline-mode tpr"
echo "  python $PROJECT/experiments/build_lowwr_query_frontier.py"
echo "  python $PROJECT/experiments/generate_opening_figures.py"
