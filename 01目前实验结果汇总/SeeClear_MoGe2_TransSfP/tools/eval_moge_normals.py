#!/usr/bin/env python3
"""Evaluate MoGe-2 normals on TransSfP frames, with and without SeeClear opacification.

Inputs (from prepare_seeclear_inputs.py and scripts/infer_opacification.py):
    <prepared>/manifest.csv
    <prepared>/rgb/<stem>.png
    <opaque>/<stem>_result.png        (SeeClear blend output)

Outputs:
    <out>/metrics_per_frame.csv
    <out>/metrics_summary.csv
    <out>/metrics_summary.md
    <out>/figs/seeclear_vs_moge.png

Normal convention: MoGe-2 output is mapped to the TransSfP GT frame by flipping
y and z (same as Poppy's moge2 guidance: x, -y, -z).

Usage:
    python -I eval_moge_normals.py \
        --prepared /mnt/workspace/results/seeclear_transsfp/pilot/inputs \
        --opaque  /mnt/workspace/results/seeclear_transsfp/pilot/opaque_0/blend \
        --out     /mnt/workspace/results/seeclear_transsfp/pilot/eval \
        --moge-ckpt /mnt/workspace/models/moge2/model.pt
"""
import argparse
import csv
import os

import numpy as np
import torch
from PIL import Image

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import cm


def load_rgb(path):
    a = np.asarray(Image.open(path).convert("RGB"), dtype=np.float32) / 255.0
    return a


def load_gt_normal(path):
    a = np.asarray(Image.open(path).convert("RGB"), dtype=np.float32) / 255.0 * 2.0 - 1.0
    n = np.linalg.norm(a, axis=-1, keepdims=True)
    return a / np.maximum(n, 1e-8)


def load_mask(path):
    return np.asarray(Image.open(path).convert("L")) > 127


def angular_error_map(pred, gt):
    p = pred / np.maximum(np.linalg.norm(pred, axis=-1, keepdims=True), 1e-8)
    g = gt / np.maximum(np.linalg.norm(gt, axis=-1, keepdims=True), 1e-8)
    cos = np.clip((p * g).sum(-1), -1.0, 1.0)
    return np.degrees(np.arccos(cos))


def angular_error_deg(pred, gt, mask):
    return angular_error_map(pred, gt)[mask]


def summarize_errors(err):
    return {
        "mean_deg": float(err.mean()),
        "median_deg": float(np.median(err)),
        "rmse_deg": float(np.sqrt((err ** 2).mean())),
        "acc_11.25": float((err < 11.25).mean() * 100.0),
        "acc_22.5": float((err < 22.5).mean() * 100.0),
        "acc_30": float((err < 30.0).mean() * 100.0),
    }


def normal_to_rgb(n, mask):
    rgb = np.clip((n + 1.0) * 0.5 * 255.0, 0, 255).astype(np.uint8)
    rgb[~mask] = 255
    return rgb


def error_to_rgb(err, mask, vmax=60.0):
    rgba = cm.get_cmap("jet")(np.clip(err / vmax, 0, 1))
    rgb = (rgba[..., :3] * 255).astype(np.uint8)
    rgb[~mask] = 255
    return rgb


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prepared", required=True)
    ap.add_argument("--opaque", required=True, help="directory with <stem>_result.png")
    ap.add_argument("--out", required=True)
    ap.add_argument("--moge-ckpt", default="/mnt/workspace/models/moge2/model.pt")
    ap.add_argument("--num-tokens", type=int, default=3600)
    ap.add_argument("--signs", default="1,-1,-1", help="axis signs mapping MoGe to GT frame")
    ap.add_argument("--max-frames", type=int, default=0)
    args = ap.parse_args()

    signs = np.array([float(s) for s in args.signs.split(",")], dtype=np.float32)
    os.makedirs(args.out, exist_ok=True)
    fig_dir = os.path.join(args.out, "figs")
    os.makedirs(fig_dir, exist_ok=True)

    with open(os.path.join(args.prepared, "manifest.csv")) as f:
        rows = list(csv.DictReader(f))
    if args.max_frames:
        rows = rows[: args.max_frames]
    print(f"{len(rows)} frames")

    from moge.model.v2 import MoGeModel
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = MoGeModel.from_pretrained(args.moge_ckpt).to(device).eval()

    @torch.no_grad()
    def infer(img):
        x = torch.tensor(img, device=device).permute(2, 0, 1).unsqueeze(0)
        out = model(x, num_tokens=args.num_tokens)
        n = out["normal"][0].float().cpu().numpy()
        n = n * signs
        return n / np.maximum(np.linalg.norm(n, axis=-1, keepdims=True), 1e-8)

    # middle frame per object (independent of metrics) for the figure
    by_obj = {}
    for r in rows:
        by_obj.setdefault(r["object"], []).append(r)
    rep = {obj: rs[len(rs) // 2] for obj, rs in by_obj.items()}

    metrics_rows = []
    fig_data = {}
    for i, r in enumerate(rows):
        stem = r["stem"]
        orig = load_rgb(os.path.join(args.prepared, "rgb", stem + ".png"))
        opaque_path = os.path.join(args.opaque, stem + "_result.png")
        if not os.path.isfile(opaque_path):
            print(f"[SKIP] no SeeClear output for {stem}")
            continue
        opaque = load_rgb(opaque_path)
        gt = load_gt_normal(r["gt"])
        mask = load_mask(r["mask"])
        if gt.shape[:2] != mask.shape:
            raise SystemExit(f"{stem}: GT/mask size mismatch")

        n_base = infer(orig)
        n_see = infer(opaque)
        e_base_map = angular_error_map(n_base, gt)
        e_see_map = angular_error_map(n_see, gt)
        e_base = e_base_map[mask]
        e_see = e_see_map[mask]
        mb = summarize_errors(e_base)
        ms = summarize_errors(e_see)
        for method, m in (("moge2", mb), ("moge2+seeclear", ms)):
            metrics_rows.append({"object": r["object"], "frame": r["frame"], "stem": stem,
                                 "method": method, "valid_px": int(mask.sum()), **m})
        if rep[r["object"]] is r:
            fig_data[r["object"]] = (orig, opaque, n_base, n_see, gt, e_base_map, e_see_map, mask)
        print(f"[{i+1}/{len(rows)}] {stem}: base {mb['mean_deg']:.2f}  "
              f"+seeclear {ms['mean_deg']:.2f}")

    per_frame = os.path.join(args.out, "metrics_per_frame.csv")
    with open(per_frame, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(metrics_rows[0]))
        w.writeheader()
        w.writerows(metrics_rows)

    # aggregate: per-object mean over frames, and overall mean over frames
    summary = []
    for method in ("moge2", "moge2+seeclear"):
        for obj in by_obj:
            sub = [m for m in metrics_rows if m["method"] == method and m["object"] == obj]
            if not sub:
                continue
            summary.append({
                "method": method, "object": obj, "frames": len(sub),
                "mean_deg": np.mean([m["mean_deg"] for m in sub]),
                "median_deg": np.mean([m["median_deg"] for m in sub]),
                "rmse_deg": np.mean([m["rmse_deg"] for m in sub]),
                "acc_11.25": np.mean([m["acc_11.25"] for m in sub]),
                "acc_22.5": np.mean([m["acc_22.5"] for m in sub]),
                "acc_30": np.mean([m["acc_30"] for m in sub]),
            })
        sub = [m for m in metrics_rows if m["method"] == method]
        if sub:
            summary.append({
                "method": method, "object": "ALL", "frames": len(sub),
                "mean_deg": np.mean([m["mean_deg"] for m in sub]),
                "median_deg": np.mean([m["median_deg"] for m in sub]),
                "rmse_deg": np.mean([m["rmse_deg"] for m in sub]),
                "acc_11.25": np.mean([m["acc_11.25"] for m in sub]),
                "acc_22.5": np.mean([m["acc_22.5"] for m in sub]),
                "acc_30": np.mean([m["acc_30"] for m in sub]),
            })

    summary_csv = os.path.join(args.out, "metrics_summary.csv")
    with open(summary_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summary[0]))
        w.writeheader()
        w.writerows(summary)

    lines = ["# SeeClear + MoGe-2 vs MoGe-2 on TransSfP held-out real",
             "", f"Frames: {len(rows)}  |  convention: signs {args.signs}", "",
             "| method | object | frames | mean | median | RMSE | acc@11.25 | acc@22.5 | acc@30 |",
             "|---|---|---|---|---|---|---|---|---|"]
    for s in summary:
        lines.append(f"| {s['method']} | {s['object']} | {s['frames']} | "
                     f"{s['mean_deg']:.2f} | {s['median_deg']:.2f} | {s['rmse_deg']:.2f} | "
                     f"{s['acc_11.25']:.1f} | {s['acc_22.5']:.1f} | {s['acc_30']:.1f} |")
    with open(os.path.join(args.out, "metrics_summary.md"), "w") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))

    # figure: 7 objects x [input, seeclear opaque, MoGe, MoGe+SeeClear, GT, err, err]
    objs = [o for o in by_obj if o in fig_data]
    ncols = 7
    fig, axes = plt.subplots(len(objs), ncols,
                             figsize=(2.0 * ncols, 2.1 * len(objs)))
    if len(objs) == 1:
        axes = axes[None, :]
    titles = ["input (I-sum)", "SeeClear opaque", "MoGe-2", "MoGe-2+SeeClear",
              "GT", "err MoGe-2", "err +SeeClear"]
    for r_i, obj in enumerate(objs):
        orig, opaque, n_base, n_see, gt, e_base, e_see, mask = fig_data[obj]
        gray = np.repeat(orig[..., :1], 3, axis=-1)
        panels = [gray, opaque, normal_to_rgb(n_base, mask), normal_to_rgb(n_see, mask),
                  normal_to_rgb(gt, mask), error_to_rgb(e_base, mask), error_to_rgb(e_see, mask)]
        for c_i, p in enumerate(panels):
            ax = axes[r_i, c_i]
            ax.imshow(p, interpolation="nearest")
            ax.set_xticks([]); ax.set_yticks([])
            if r_i == 0:
                ax.set_title(titles[c_i], fontsize=8)
            if c_i == 0:
                ax.set_ylabel(obj, fontsize=8)
    fig.tight_layout()
    fig_path = os.path.join(fig_dir, "seeclear_vs_moge.png")
    fig.savefig(fig_path, dpi=140, bbox_inches="tight")
    print("figure ->", fig_path)


if __name__ == "__main__":
    main()
