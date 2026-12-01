#!/usr/bin/env python3
"""Build SeeClear's rgb_dir/mask_dir layout from held-out TransSfP real frames.

For each frame we write:
    <out>/rgb/<object>_<idx>.png          I-sum (mono) replicated to RGB
    <out>/mask/<object>_<idx>/mask_0.png  TransSfP foreground mask
    <out>/manifest.csv                    object, frame, source paths

Usage:
    python -I prepare_seeclear_inputs.py --out <dir> [--frames all|3]
"""
import argparse
import csv
import os
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

OBJECTS = [
    "hemi-sphere-big",
    "hemi-sphere-small",
    "bird-back",
    "cat-back",
    "cat-front",
    "tiny-cup",
    "tiny-cup-edges",
]


def pick_indices(n, mode):
    if mode == "all":
        return list(range(1, n + 1))
    return [int(q * (n - 1) + 0.5) + 1 for q in (0.25, 0.5, 0.75)]


def normalize_gray(gray, mode):
    """gray: uint8 HxW. Returns uint8 HxW."""
    if mode == "none":
        return gray
    if mode == "pct":
        lo, hi = np.percentile(gray, [1, 99])
        if hi <= lo:
            return gray
        out = (gray.astype(np.float32) - lo) * (255.0 / (hi - lo))
        return np.clip(out, 0, 255).astype(np.uint8)
    if mode == "clahe":
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        return clahe.apply(gray)
    raise ValueError(mode)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="/mnt/workspace/datasets/TransSfP/real-world")
    ap.add_argument("--out", required=True)
    ap.add_argument("--frames", choices=["all", "3"], default="all")
    ap.add_argument("--normalize", choices=["none", "pct", "clahe"], default="none")
    args = ap.parse_args()

    src = Path(args.src)
    out = Path(args.out)
    rgb_dir = out / "rgb"
    mask_root = out / "mask"
    rgb_dir.mkdir(parents=True, exist_ok=True)
    mask_root.mkdir(parents=True, exist_ok=True)

    rows = []
    for obj in OBJECTS:
        obj_dir = src / obj
        isum = sorted((obj_dir / "I-sum").glob("*.png"))
        masks = sorted((obj_dir / "masks").glob("*.png"))
        normals = sorted((obj_dir / "normals-png").glob("*.png"))
        if not (len(isum) == len(masks) == len(normals)):
            raise SystemExit(f"{obj}: counts differ I-sum={len(isum)} mask={len(masks)} "
                             f"normal={len(normals)}")
        for idx in pick_indices(len(isum), args.frames):
            i = idx - 1
            stem = f"{obj}_{idx:03d}"
            gray = np.asarray(Image.open(isum[i]).convert("L"))
            gray = normalize_gray(gray, args.normalize)
            rgb = Image.fromarray(gray).convert("RGB")
            rgb.save(rgb_dir / f"{stem}.png")
            stem_mask = mask_root / stem
            stem_mask.mkdir(parents=True, exist_ok=True)
            Image.open(masks[i]).convert("L").save(stem_mask / "mask_0.png")
            rows.append({
                "object": obj,
                "frame": idx,
                "stem": stem,
                "prep": args.normalize,
                "isum": str(isum[i]),
                "mask": str(masks[i]),
                "gt": str(normals[i]),
            })
        print(f"{obj}: {len(isum)} frames, selected {len(pick_indices(len(isum), args.frames))}")

    with open(out / "manifest.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {len(rows)} frames -> {out}")


if __name__ == "__main__":
    main()
