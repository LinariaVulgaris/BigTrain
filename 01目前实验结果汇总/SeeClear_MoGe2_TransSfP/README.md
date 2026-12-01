# SeeClear + MoGe-2 baseline on TransSfP (2026-12-01)

本目录内容：

```
figs/raw_input.png         raw I-sum 输入：MoGe-2 vs MoGe-2+SeeClear（7 物体 × 7 面板）
figs/pct_normalized.png    1–99% 分位拉伸后同上
figs/clahe_normalized.png  CLAHE 后同上
metrics/{raw,pct,clahe}/   逐帧 / 汇总指标（csv + md）
tools/                     输入准备、评估、一键复现脚本
```

图中每行一个物体，列依次为：输入 I-sum、SeeClear 不透明化结果、MoGe-2 法线、
MoGe-2+SeeClear 法线、GT 法线、MoGe-2 角度误差、+SeeClear 角度误差。

## 设置

- SeeClear 官方推理（`baselines/SeeClear`，demo checkpoint，epoch 397），10 步 UniPC，seed 42
- 输入：TransSfP held-out real 7 个物体共 299 帧；`I-sum`（单通道）复制为 RGB
- mask：TransSfP 自带 `masks/`，走 `--mask-source` 等价的直接 mask 路径
- 深度/法线：MoGe-2 ViT-L normal，本地权重 `/mnt/workspace/models/moge2/model.pt`
  - `num_tokens=3600`，原生分辨率 1232x1028
  - 坐标约定：MoGe 输出乘 `(x, -y, -z)` 对齐 TransSfP GT（与 Poppy 的 moge2 guidance 一致）
- GT：`normals-png`（*2-1 后归一化），mask 内统计
- 指标：mean / median / RMSE / acc@11.25 / acc@22.5 / acc@30，逐帧后按物体平均

## 结果（mean angular error，度）

| method | ALL (299) | hemi-big (14) | hemi-small (16) | bird (53) | cat-back (45) | cat-front (46) | tiny-cup (61) | tiny-cup-edges (64) |
|---|---|---|---|---|---|---|---|---|
| MoGe-2 | 27.60 | 53.72 | 48.81 | 38.94 | 24.14 | 23.98 | 20.08 | 19.40 |
| MoGe-2 + SeeClear | **26.52** | **49.95** | **46.29** | **35.50** | **23.04** | 24.60 | **18.51** | 20.50 |
| delta | **-1.08** | -3.77 | -2.52 | -3.45 | -1.10 | +0.62 | -1.57 | +1.09 |

ALL 其他指标：

| method | median | RMSE | acc@11.25 | acc@22.5 | acc@30 |
|---|---|---|---|---|---|
| MoGe-2 | 24.44 | 33.23 | 20.9 | 52.0 | 66.4 |
| +SeeClear | 23.19 | 32.02 | 22.3 | 52.2 | 66.8 |

逐帧配对（299 帧）：mean delta **-1.08°**，sd 4.48，t = -4.17；
191 帧变好 / 108 帧变差。改善虽小但统计显著。

## 消融：输入强度归一化（pct / CLAHE）

对 I-sum 先做归一化再同时喂给 MoGe-2 和 SeeClear，检验"SeeClear 收益小是因为输入太暗"这个假设。
`pct` = 1–99% 分位拉伸；`clahe` = CLAHE(clipLimit=2.0, tile 8×8)。共 299 帧。

ALL 指标（median / RMSE / acc 都是 +SeeClear 那一列的）：

| variant | MoGe-2 ALL | +SeeClear ALL | delta | paired t | 改善帧 | median | RMSE | acc@11.25 | acc@22.5 | acc@30 |
|---|---|---|---|---|---|---|---|---|---|---|
| raw | 27.60 | 26.52 | -1.08 | -4.17 | 191/299 | 23.19 | 32.02 | 22.3 | 52.2 | 66.8 |
| pct | 27.51 | 27.33 | -0.18 | -0.63 | 152/299 | 24.17 | 32.73 | 20.6 | 50.1 | 65.3 |
| clahe | 27.79 | **25.69** | **-2.10** | **-8.88** | **213/299** | 22.17 | 31.27 | 24.0 | 55.4 | 69.1 |

逐物体 delta（+SeeClear − MoGe-2，负数为改善）：

| variant | hemi-big | hemi-small | bird | cat-back | cat-front | tiny-cup | tiny-cup-edges |
|---|---|---|---|---|---|---|---|
| raw | -3.77 | -2.52 | -3.45 | -1.10 | +0.62 | -1.57 | +1.09 |
| pct | -1.64 | -1.02 | -3.28 | +0.36 | +3.55 | -0.82 | +0.48 |
| clahe | -4.07 | -2.06 | -2.79 | -2.53 | -0.07 | -3.55 | -0.89 |

结论：

1. **归一化并没有让 MoGe-2 本体变好**（pct 27.51 / clahe 27.79 vs raw 27.60）。
   所以"输入太暗导致 MoGe-2 失效"不成立，至少不是全局强度的问题。
2. **但 CLAHE 让 SeeClear 的增益翻倍**（-2.10° vs -1.08°，t 从 -4.17 到 -8.88），
   且 7 个物体里 6 个改善、`cat-front` / `tiny-cup-edges` 的负收益也基本抹平。
   合理机制：局部对比度提升后，SeeClear 生成的不透明外观有更可信的明暗/反射结构，
   从而给 MoGe-2 提供了更多几何线索，而不只是轮廓。
3. **pct 拉伸反而有害**（cat-front +3.55°）：1–99% 拉伸把暗背景压死、高光裁掉，
   SeeClear 在低对比背景上生成的外观更"平"，误导 MoGe-2。
4. **半球依然无解**（三个 variant 都在 46–53°）：SeeClear 把半球生成为一整块纯色圆盘，
   没有任何明暗渐变，MoGe-2 只能输出常量法线。这个失败模式不是输入对比度能解决的，
   瓶颈在生成器的外观先验——它没有为透明球体补出可推断曲率的 shading。

## 观察

1. SeeClear 能把透明玻璃物体生成为**轮廓正确、外观合理的不透明物体**（如高脚杯、猫/鸟形摆件），
   颜色是模型生成的（多为琥珀色），不是输入携带的。
2. 但生成结果**缺少可信的表面明暗**：半球被生成为近似平坦的色块，MoGe-2 仍然输出常量法线。
   因此对半球这类“需要真实曲率线索”的物体，改善主要来自轮廓/遮挡，而不是几何。
3. 对已有折射边缘的杯子和 bird，轮廓改善带来 1–3.8° 的收益；对 cat-front / tiny-cup-edges 反而变差。
4. acc@11.25 提升 1.4 个点，acc@22.5 / acc@30 基本不变：SeeClear 主要让“本来就不太错”的像素更准，
   没有解决最难的那部分像素。

## 重要 caveat

- TransSfP 是单色偏振相机数据，`I-sum` 是灰度图；SeeClear 与 MoGe-2 都在 RGB 上训练，
  这是分布外输入，绝对分数不代表 SeeClear 在真实彩色照片上的水平。
- CLAHE 只试了 `clipLimit=2.0`、tile 8×8 一组超参，没有扫参；不能排除更激进的局部增强还有收益。
- 各 variant 的 baseline 本身也不同（27.60 / 27.51 / 27.79），delta 是相对各自 baseline 的；
  跨 variant 比较应看 +SeeClear 的绝对分数（26.52 / 27.33 / 25.69）。
- 坐标符号统一取 `(x, -y, -z)`；半球存在平面内 180° 歧义，但 baseline 与 +SeeClear 同等受影响。
- 与 TransSfP 论文的 17.22° 不可直接比较：TransSfP 使用 DoLP/AoLP/prior normals 且训练过；
  这里的两种 MoGe-2 都是零样本，输入还只有灰度强度。

## 复现

```bash
bash /mnt/workspace/baselines/tools/seeclear_transsfp/run_full.sh
bash /mnt/workspace/baselines/tools/seeclear_transsfp/run_norm.sh   # pct + clahe 消融
# 产物
#   results/seeclear_transsfp/full/STATUS            START/DONE
#   results/seeclear_transsfp/full/opaque_0/blend/   SeeClear 不透明化结果
#   results/seeclear_transsfp/full/eval/metrics_summary.md
#   results/seeclear_transsfp/full/eval/metrics_per_frame.csv
#   results/seeclear_transsfp/full/eval/figs/seeclear_vs_moge.png
#   results/seeclear_transsfp/norm_{pct,clahe}/eval/... 同上结构
```

耗时（A10 24G）：全量 299 帧 11 分 09 秒（SeeClear ~6 min，评估 ~4.5 min）；
两个归一化 variant 串行共约 23 分钟（21:06 → 21:29）。
