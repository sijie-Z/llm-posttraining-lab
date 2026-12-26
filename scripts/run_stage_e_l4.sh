#!/usr/bin/env bash
# Turnkey Stage E runner (Colab L4 with Google Drive persistence).
# Step 1 of two-step elimination: Replay=0%, compare lr=3e-5 vs 4e-5 across ep=1.0/1.5/2.0
# evaluated strictly on dev + hard_dev + validation (Minimal screen).
set -euo pipefail

export PYTHONPATH=src
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
OUT="${OUT:-/content/drive/MyDrive/ai_forge_runs/stage_e_v35}"
DATASET_MANIFEST="${DATASET_MANIFEST:-/content/drive/MyDrive/ai_forge_runs/stage_d_v35/sft-v3-filtered/sft_filtered.manifest.json}"
mkdir -p "$OUT"

if [ ! -f "$OUT/module_audit_9b.json" ]; then
  python3 scripts/audit_lora_modules.py \
    --config configs/sft_9b_formal_l4.yaml \
    --load-in-4bit --apply-lora --grad-check \
    --out "$OUT/module_audit_9b.json"
fi

for LR in 3.0e-5 4.0e-5; do
  TAG="lr_${LR}"
  CFG="$OUT/cfg_${TAG}.yaml"
  sed "s/^epochs: .*/epochs: 2/; s/^lr: .*/lr: ${LR}/; s/^warmup_ratio: .*/warmup_ratio: 0.10/; s/^save_every_steps: .*/save_every_steps: 15/; s/^save_total_limit: .*/save_total_limit: 6/" \
    configs/sft_9b_formal_l4.yaml > "$CFG"

  echo "=== [Stage E] Train SFT-v3 ${TAG} (Replay=0%, epochs=2) ==="
  python3 scripts/train_sft_qlora.py \
    --config "$CFG" \
    --dataset-manifest "$DATASET_MANIFEST" \
    --kind "${TRAIN_KIND:-pilot}" \
    --module-audit "$OUT/module_audit_9b.json" \
    --out "$OUT/sft-v3-${TAG}"

  echo "=== [Stage E] Validate & Screen ${TAG} final adapter on dev+validation+hard_dev ==="
  python3 scripts/validate_adapter.py \
    --run-dir "$OUT/sft-v3-${TAG}" \
    --module-audit "$OUT/module_audit_9b.json" \
    --load-in-4bit --out "$OUT/sft-v3-${TAG}/adapter_validation.json"

  python3 scripts/sample_trajectories.py \
    --config "$CFG" --adapter "$OUT/sft-v3-${TAG}/adapter" \
    --tasks-dir tasks/v0.4 --manifest tasks/v0.4/manifest.json \
    --splits dev,validation --prompt-mode minimal --enable-thinking false \
    --attempts 1 --temperature 0.0 --max-new-tokens 256 --load-in-4bit --resume \
    --out "$OUT/eval-${TAG}-devval-minimal"

  python3 scripts/sample_trajectories.py \
    --config "$CFG" --adapter "$OUT/sft-v3-${TAG}/adapter" \
    --tasks-dir tasks/hard_v1 --manifest tasks/hard_v1/manifest.json \
    --splits hard_dev --prompt-mode minimal --enable-thinking false \
    --attempts 1 --temperature 0.0 --max-new-tokens 256 --load-in-4bit --resume \
    --out "$OUT/eval-${TAG}-hard_dev-minimal"
done

echo "=== STAGE E STEP 1 COMPLETE: inspect summaries & checkpoints before optional Replay=10% / DPO ==="
