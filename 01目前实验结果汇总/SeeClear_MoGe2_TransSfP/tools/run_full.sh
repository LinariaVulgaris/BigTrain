#!/usr/bin/env bash
# Full SeeClear + MoGe-2 evaluation on all held-out TransSfP real frames (299).
# Writes STATUS/DONE markers so the run can be checked without the chat session.
set -euo pipefail

ROOT=/mnt/workspace
OUT=$ROOT/results/seeclear_transsfp/full
SC=$ROOT/baselines/SeeClear
TOOLS=$ROOT/baselines/tools/seeclear_transsfp
LOG=$OUT/run.log

mkdir -p "$OUT"
echo "START $(date -Is)" > "$OUT/STATUS"

trap 'echo "FAILED $(date -Is)" > "$OUT/STATUS"' ERR

echo "[1/3] preparing inputs $(date -Is)"
python -I "$TOOLS/prepare_seeclear_inputs.py" --out "$OUT/inputs" --frames all

echo "[2/3] SeeClear opacification $(date -Is)"
cd "$SC"
.venv/bin/python scripts/infer_opacification.py \
  --rgb_dir "$OUT/inputs/rgb" \
  --mask_dir "$OUT/inputs/mask" \
  --output_base "$OUT/opaque" \
  --opacification_ckpt pretrained_models/seeclear_opacification.ckpt \
  --config configs/opacification_inference.yaml \
  --mask_refiner_path pretrained_models/mask_refiner.pth \
  --unipc_steps 10 --seeds 42 --batch_size 1 --prep_mode fast \
  --timing_json "$OUT/timing.json"

echo "[3/3] MoGe-2 evaluation $(date -Is)"
cd "$ROOT"
python -I "$TOOLS/eval_moge_normals.py" \
  --prepared "$OUT/inputs" \
  --opaque "$OUT/opaque_0/blend" \
  --out "$OUT/eval" \
  --moge-ckpt /mnt/workspace/models/moge2/model.pt

echo "DONE $(date -Is)" > "$OUT/STATUS"
touch "$OUT/DONE"
