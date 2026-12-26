#!/usr/bin/env bash
# Turnkey Stage C runner (Colab L4, ~3-5 CU, env-v0.4.3-whitelist).
# Evaluates native Qwen/Qwen3.5-9B (minimal + strong) on dev/hard_dev/validation
# (plus historical generalization aggregate) and samples train_balanced_v3 for
# the strictly filtered Native Replay pool.
set -euo pipefail

export PYTHONPATH=src
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
OUT="${OUT:-/content/drive/MyDrive/ai_forge_runs/stage_c_v35}"
mkdir -p "$OUT"

echo "=== [Stage C 1/4] Native 9B minimal: dev + validation + generalization ==="
python3 scripts/sample_trajectories.py \
  --config configs/sft_9b_formal_l4.yaml \
  --tasks-dir tasks/v0.4 --manifest tasks/v0.4/manifest.json \
  --splits dev,validation,generalization --prompt-mode minimal --enable-thinking false \
  --attempts 1 --temperature 0.0 --max-new-tokens 256 --load-in-4bit --resume \
  --out "$OUT/native-9b-v041-minimal"

echo "=== [Stage C 2/4] Native 9B strong: dev + validation + generalization ==="
python3 scripts/sample_trajectories.py \
  --config configs/sft_9b_formal_l4.yaml \
  --tasks-dir tasks/v0.4 --manifest tasks/v0.4/manifest.json \
  --splits dev,validation,generalization --prompt-mode strong --enable-thinking false \
  --attempts 1 --temperature 0.0 --max-new-tokens 256 --load-in-4bit --resume \
  --out "$OUT/native-9b-v041-strong"

echo "=== [Stage C 3/4] Native 9B minimal + strong: hard_dev (32) ==="
for MODE in minimal strong; do
  python3 scripts/sample_trajectories.py \
    --config configs/sft_9b_formal_l4.yaml \
    --tasks-dir tasks/hard_v1 --manifest tasks/hard_v1/manifest.json \
    --splits hard_dev --prompt-mode "$MODE" --enable-thinking false \
    --attempts 1 --temperature 0.0 --max-new-tokens 256 --load-in-4bit --resume \
    --out "$OUT/native-9b-hard_dev-${MODE}"
done

echo "=== [Stage C 4/4] Native Replay pool on train_balanced_v3 (strict RBW filter) ==="
python3 scripts/sample_trajectories.py \
  --config configs/sft_9b_formal_l4.yaml \
  --tasks-dir tasks/train_balanced_v3 --manifest tasks/train_balanced_v3/manifest.json \
  --splits train --prompt-mode strong --enable-thinking false \
  --attempts 1 --temperature 0.0 --max-new-tokens 256 --load-in-4bit --resume \
  --out "$OUT/native-replay-raw-tb3"

python3 scripts/filter_rejection_samples.py \
  --inputs "$OUT/native-replay-raw-tb3/trajectories_passed.jsonl" \
  --failed-inputs "$OUT/native-replay-raw-tb3/trajectories_failed.jsonl" \
  --tasks-dirs tasks/train_balanced_v3 \
  --out-dir "$OUT/native-replay-filtered" \
  --forbid-blind-write --prompt-mix minimal:0.7,strong:0.3 --strip-think \
  --max-per-task 1 --source-type model_generated

echo "=== STAGE C COMPLETE: $OUT ==="
