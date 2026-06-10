#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${PROJECT_ROOT}"
PYTHON_BIN="$(command -v python || command -v python3)"
RUN_DIR="${PROJECT_ROOT}/results/lsr/2026-03-24_00-35-17"
MODEL_ID=""
CAPTION_FILE="${PROJECT_ROOT}/annotations/captions_train2017.json"
SEED="2025"
REAL_DIR=""
TREE_RING_COUNT="100"
SKIP_TREE_RING="0"
ADAPTIVE_ONLY="0"
OPENWORLD_ONLY="0"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --run-dir)
      RUN_DIR="$2"
      shift 2
      ;;
    --model-id)
      MODEL_ID="$2"
      shift 2
      ;;
    --caption-file)
      CAPTION_FILE="$2"
      shift 2
      ;;
    --seed)
      SEED="$2"
      shift 2
      ;;
    --real-dir)
      REAL_DIR="$2"
      shift 2
      ;;
    --tree-ring-count)
      TREE_RING_COUNT="$2"
      shift 2
      ;;
    --skip-tree-ring)
      SKIP_TREE_RING="1"
      shift
      ;;
    --adaptive-only)
      ADAPTIVE_ONLY="1"
      shift
      ;;
    --openworld-only)
      OPENWORLD_ONLY="1"
      shift
      ;;
    *)
      echo "Unknown argument: $1" >&2
      exit 1
      ;;
  esac
done

if [[ -z "${MODEL_ID}" ]]; then
  if [[ -d "${PROJECT_ROOT}/model/stable-diffusion-v1-4/vae" ]]; then
    MODEL_ID="${PROJECT_ROOT}/model/stable-diffusion-v1-4"
  elif [[ -d "${PROJECT_ROOT}/model/stable-diffusion-v1-5-main/vae" ]]; then
    MODEL_ID="${PROJECT_ROOT}/model/stable-diffusion-v1-5-main"
  else
    MODEL_ID="runwayml/stable-diffusion-v1-5"
  fi
fi

OUT_ROOT="${PROJECT_ROOT}/results/security"
ADAPTIVE_OUT="${OUT_ROOT}/adaptive_whitebox_seed${SEED}"
OPENWORLD_OUT="${OUT_ROOT}/openworld_fpr_seed${SEED}"
TREE_RING_PROMPT_FILE="${OUT_ROOT}/tree_ring_prompt_seed${SEED}.json"
TREE_RING_RUN="openworld_seed${SEED}"
TREE_RING_OUT="${PROJECT_ROOT}/baselines/tree-ring-watermark-main/fid_outputs/coco/${TREE_RING_RUN}/w_gen"

mkdir -p "${OUT_ROOT}"
export CAPTION_FILE SEED TREE_RING_COUNT TREE_RING_PROMPT_FILE

if [[ "${OPENWORLD_ONLY}" != "1" ]]; then
  echo "[1/3] Running adaptive white-box attack"
  "${PYTHON_BIN}" -u "${PROJECT_ROOT}/experiments/run_adaptive_whitebox_attack.py" \
    --run-dir "${RUN_DIR}" \
    --output-dir "${ADAPTIVE_OUT}" \
    --model-id "${MODEL_ID}" \
    --caption-file "${CAPTION_FILE}" \
    --seed "${SEED}" \
    --n-eval 100 \
    --n-clean 100 | tee "${ADAPTIVE_OUT}.log"
fi

if [[ "${ADAPTIVE_ONLY}" != "1" ]]; then
  if [[ "${SKIP_TREE_RING}" != "1" ]]; then
    echo "[2/3] Preparing Tree-Ring negatives"
    "${PYTHON_BIN}" - <<'PY'
import json
import os
from pathlib import Path
from protocol_alignment import sample_prompt_splits

caption_file = os.environ["CAPTION_FILE"]
seed = int(os.environ["SEED"])
n = int(os.environ["TREE_RING_COUNT"])
out_path = Path(os.environ["TREE_RING_PROMPT_FILE"])
splits = sample_prompt_splits(
    caption_file,
    seed=seed,
    train_count=200,
    eval_count=max(n, 100),
    clean_count=100,
    carrier_count=200,
)
prompts = list(splits.eval[:n])
payload = {
    "images": [{"id": i, "file_name": f"{i:04d}.png"} for i in range(len(prompts))],
    "annotations": [{"id": i, "image_id": i, "caption": prompt} for i, prompt in enumerate(prompts)],
}
out_path.parent.mkdir(parents=True, exist_ok=True)
with out_path.open("w", encoding="utf-8") as f:
    json.dump(payload, f, indent=2, ensure_ascii=False)
print(out_path)
PY

    TREE_RING_GT="${RUN_DIR}/clean_base"
    if [[ -n "${REAL_DIR}" && -d "${REAL_DIR}" ]]; then
      TREE_RING_GT="${REAL_DIR}"
    fi

    (
      cd "${PROJECT_ROOT}/baselines/tree-ring-watermark-main"
      "${PYTHON_BIN}" -u run_tree_ring_watermark_fid.py \
        --run_name "${TREE_RING_RUN}" \
        --start 0 \
        --end "${TREE_RING_COUNT}" \
        --image_length 512 \
        --model_id "${MODEL_ID}" \
        --guidance_scale 7.5 \
        --num_inference_steps 50 \
        --test_num_inference_steps 50 \
        --w_channel 3 \
        --w_pattern ring \
        --prompt_file "${TREE_RING_PROMPT_FILE}" \
        --gt_folder "${TREE_RING_GT}" \
        --run_no_w
    )
  fi

  echo "[3/3] Running open-world FPR"
  OPENWORLD_ARGS=(
    --run-dir "${RUN_DIR}"
    --output-dir "${OPENWORLD_OUT}"
    --model-id "${MODEL_ID}"
    --caption-file "${CAPTION_FILE}"
    --seed "${SEED}"
    --n-pos 100
    --n-calibration 100
    --n-neg 100
  )

  if [[ -n "${REAL_DIR}" && -d "${REAL_DIR}" ]]; then
    OPENWORLD_ARGS+=(--real-dir "${REAL_DIR}")
  fi
  if [[ -d "${TREE_RING_OUT}" ]]; then
    OPENWORLD_ARGS+=(--tree-ring-dir "${TREE_RING_OUT}")
  fi

  "${PYTHON_BIN}" -u "${PROJECT_ROOT}/experiments/run_openworld_fpr.py" "${OPENWORLD_ARGS[@]}" | tee "${OPENWORLD_OUT}.log"
fi

echo
echo "[DONE] Adaptive summary: ${ADAPTIVE_OUT}/adaptive_attack_summary.json"
echo "[DONE] Open-world summary: ${OPENWORLD_OUT}/openworld_fpr_summary.json"
