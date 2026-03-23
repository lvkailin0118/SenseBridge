#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
MAIN_PY="${REPO_DIR}/main.py"
OUTPUT_ROOT="${OUTPUT_ROOT:-${REPO_DIR}/output/PMQA_OT}"

PMQA_WARMUP_STEPS="${PMQA_WARMUP_STEPS:-10000}"
PMQA_SIM_METRIC="${PMQA_SIM_METRIC:-cosine}"
PMQA_JOINT_LOSS="${PMQA_JOINT_LOSS:-False}"

PROTO_K="${PROTO_K:-4}"
PROTO_CLASSES_PER_STEP="${PROTO_CLASSES_PER_STEP:-8}"
PROTO_SAMPLES_PER_CLASS="${PROTO_SAMPLES_PER_CLASS:-8}"
PROTO_OT_WEIGHT="${PROTO_OT_WEIGHT:-0.1}"
PROTO_LOCAL_WEIGHT="${PROTO_LOCAL_WEIGHT:-0.3}"
PROTO_OT_REG="${PROTO_OT_REG:-0.1}"
PROTO_OT_ITERS="${PROTO_OT_ITERS:-50}"
PROTO_WARMUP_EPOCHS="${PROTO_WARMUP_EPOCHS:-1000}"

run_one() {
  local query="$1"
  local retrieval="$2"
  local results_dir="$3"

  if [[ -e "${results_dir}/performance-evaluation-results" || -e "${results_dir}/result.txt" ]]; then
    echo "[WARN] Existing final evaluation outputs detected: ${results_dir}/performance-evaluation-results or ${results_dir}/result.txt"
    echo "[WARN] Rename or move them first if you want to rerun final evaluation."
  fi

  python "$MAIN_PY" \
    --resume \
    --query_modality "${query}" \
    --retrieval_modality "${retrieval}" \
    --ce_auto_dominant pmqa \
    --pmqa_force_dominant none \
    --pmqa_joint_loss "${PMQA_JOINT_LOSS}" \
    --pmqa_warmup_steps "${PMQA_WARMUP_STEPS}" \
    --pmqa_similarity_metric "${PMQA_SIM_METRIC}" \
    \
    --triplet_ot_mode proto \
    --proto_k "${PROTO_K}" \
    --proto_classes_per_step "${PROTO_CLASSES_PER_STEP}" \
    --proto_samples_per_class "${PROTO_SAMPLES_PER_CLASS}" \
    --proto_ot_weight "${PROTO_OT_WEIGHT}" \
    --proto_local_weight "${PROTO_LOCAL_WEIGHT}" \
    --proto_ot_reg "${PROTO_OT_REG}" \
    --proto_ot_iters "${PROTO_OT_ITERS}" \
    --proto_warmup_epochs "${PROTO_WARMUP_EPOCHS}" \
    --results_dir "${results_dir}"
}

# Run fused retrieval plus single-modality retrieval baselines for each query.

run_one audio tactile "${OUTPUT_ROOT}/Triple-CMR-query-audio-Retrieval-tactile-dom-adaptive_PMQA"
run_one audio visual  "${OUTPUT_ROOT}/Triple-CMR-query-audio-Retrieval-visual-dom-adaptive_PMQA"
run_one audio fused   "${OUTPUT_ROOT}/Triple-CMR-query-audio-dom-adaptive_PMQA"

run_one tactile fused   "${OUTPUT_ROOT}/Triple-CMR-query-tactile-dom-adaptive_PMQA"
run_one tactile audio   "${OUTPUT_ROOT}/Triple-CMR-query-tactile-Retrieval-audio-dom-adaptive_PMQA"
run_one tactile visual  "${OUTPUT_ROOT}/Triple-CMR-query-tactile-Retrieval-visual-dom-adaptive_PMQA"

run_one visual fused   "${OUTPUT_ROOT}/Triple-CMR-query-visual-dom-adaptive_PMQA"
run_one visual audio   "${OUTPUT_ROOT}/Triple-CMR-query-visual-Retrieval-audio-dom-adaptive_PMQA"
run_one visual tactile "${OUTPUT_ROOT}/Triple-CMR-query-visual-Retrieval-tactile-dom-adaptive_PMQA"
