#!/usr/bin/env bash
# Turnkey Stage D runner (Colab A100/G4, env-v0.4.3-whitelist).
# 1) Single-config Qwen3.8-27B reference baseline (NO 3-tier thinking ablation).
# 2) Resumable per-task Rejection Sampling on train_balanced_v3 persisted to Drive.
set -euo pipefail

export PYTHONPATH=src
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
OUT="${OUT:-/content/drive/MyDrive/ai_forge_runs/stage_d_v35}"
mkdir -p "$OUT"

VRAM_MB=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -n1 | tr -d ' ')
QUANT_FLAG=""
if [ "${VRAM_MB:-0}" -lt 70000 ]; then
  QUANT_FLAG="--load-in-4bit"
fi
echo "GPU VRAM=${VRAM_MB} MiB | QUANT_FLAG='${QUANT_FLAG}'"

echo "=== [Stage D 1/3] Qwen3.8-27B reference: hard_dev (32) + v0.4 dev/validation ==="
python3 scripts/sample_trajectories.py \
  --config configs/eval_qwen38_27b.yaml \
  --tasks-dir tasks/hard_v1 --manifest tasks/hard_v1/manifest.json \
  --splits hard_dev --prompt-mode strong --reasoning-effort low \
  --attempts 1 --temperature 0.0 --max-new-tokens 512 --resume $QUANT_FLAG \
  --out "$OUT/qwen38-27b-hard_dev-strong"

python3 scripts/sample_trajectories.py \
  --config configs/eval_qwen38_27b.yaml \
  --tasks-dir tasks/v0.4 --manifest tasks/v0.4/manifest.json \
  --splits dev,validation --prompt-mode strong --reasoning-effort low \
  --attempts 1 --temperature 0.0 --max-new-tokens 512 --resume $QUANT_FLAG \
  --out "$OUT/qwen38-27b-devval-strong"

echo "=== [Stage D 2/3] Qwen3.8-27B Rejection Sampling on train_balanced_v3 (N=4, resumable) ==="
python3 scripts/sample_trajectories.py \
  --config configs/eval_qwen38_27b.yaml \
  --tasks-dir tasks/train_balanced_v3 --manifest tasks/train_balanced_v3/manifest.json \
  --splits train --prompt-mode strong --reasoning-effort low \
  --attempts "${ATTEMPTS:-4}" --temperature 0.7 --top-p 0.9 --max-new-tokens 512 --resume $QUANT_FLAG \
  --out "$OUT/teacher-rs-tb3-raw"

echo "=== [Stage D 3/3] 3-layer policy-aware filter + 70/30 Student mix + Gate B audit sheet ==="
python3 scripts/filter_rejection_samples.py \
  --inputs "$OUT/teacher-rs-tb3-raw/trajectories_passed.jsonl" \
  --failed-inputs "$OUT/teacher-rs-tb3-raw/trajectories_failed.jsonl" \
  --tasks-dirs tasks/train_balanced_v3 \
  --out-dir "$OUT/sft-v3-filtered" \
  --forbid-blind-write --prompt-mix minimal:0.7,strong:0.3 --strip-think \
  --max-per-task 2 --source-type model_generated

echo "=== STAGE D COMPLETE (Inspect audit_sample.md & filter_report.json before Stage E!) ==="
