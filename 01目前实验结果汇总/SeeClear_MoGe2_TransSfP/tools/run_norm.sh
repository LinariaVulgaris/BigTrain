#!/usr/bin/env bash
# Input-normalization ablation: I-sum -> {pct 1-99% stretch, CLAHE}, then
# MoGe-2 baseline and SeeClear + MoGe-2 on the same normalized inputs.
set -uo pipefail

ROOT=/mnt/workspace
SC=$ROOT/baselines/SeeClear
TOOLS=$ROOT/baselines/tools/seeclear_transsfp
BASE=$ROOT/results/seeclear_transsfp

run_variant() {
  mode=$1
  OUT=$BASE/norm_$mode
  mkdir -p "$OUT"
  echo "START $mode $(date -Is)" > "$OUT/STATUS"

  python -I "$TOOLS/prepare_seeclear_inputs.py" \
    --out "$OUT/inputs" --frames all --normalize "$mode" || return 1

  ( cd "$SC" && .venv/bin/python scripts/infer_opacification.py \
      --rgb_dir "$OUT/inputs/rgb" \
      --mask_dir "$OUT/inputs/mask" \
      --output_base "$OUT/opaque" \
      --opacification_ckpt pretrained_models/seeclear_opacification.ckpt \
      --config configs/opacification_inference.yaml \
      --mask_refiner_path pretrained_models/mask_refiner.pth \
      --unipc_steps 10 --seeds 42 --batch_size 1 --prep_mode fast \
      --timing_json "$OUT/timing.json" ) || return 1

  python -I "$TOOLS/eval_moge_normals.py" \
    --prepared "$OUT/inputs" \
    --opaque "$OUT/opaque_0/blend" \
    --out "$OUT/eval" \
    --moge-ckpt /mnt/workspace/models/moge2/model.pt || return 1

  echo "DONE $mode $(date -Is)" > "$OUT/STATUS"
  touch "$OUT/DONE"
}

for mode in pct clahe; do
  echo "=== $mode $(date -Is)"
  if run_variant "$mode"; then
    echo "=== $mode OK $(date -Is)"
  else
    echo "FAILED $(date -Is)" > "$BASE/norm_$mode/STATUS"
    echo "=== $mode FAILED $(date -Is)"
  fi
done
echo "ALL FINISHED $(date -Is)" > "$BASE/norm_ALL_STATUS"
touch "$BASE/norm_ALL_DONE"
