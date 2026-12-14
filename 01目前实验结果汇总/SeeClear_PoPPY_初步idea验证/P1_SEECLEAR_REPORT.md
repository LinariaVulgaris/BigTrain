# P1: SeeClear → MoGe-2 → PoPPY on the 21-frame TransSfP pilot

日期：2026-12-14。GPU：A10 24G。每帧 100 步 test-time 优化，约 2 分钟/帧。

## 设置

- 数据：`datasets/TransSfP_poppy_pilot_512`，7 物体 × 3 帧 = 21 帧，512×512。
- 四路对比（同一批帧、同一 512 分辨率、同一物体 mask；全部从保存的 normal npz 重算）：
  - `MoGe`：I-sum → MoGe-2，无优化（`base`）
  - `SC+MoGe`：SeeClear 不透明图 → MoGe-2，无优化（`seeclear_base_512`）
  - `PoPPY`：I-sum → MoGe-2 → 100 步偏振物理优化（`full_official`）
  - `SC+PoPPY`：SeeClear 不透明图 → MoGe-2 → 100 步优化（`seeclear_full_official`）
- 优化变量：逐像素 Ls、normal_offset（后半程）、image_offset（lr 1e-5）；
  SeeClear / MoGe 权重冻结。
- 注：早期版本把 `seeclear_transsfp/full/eval`（原始 1232×1028 分辨率）的结果
  与 512 下的 PoPPY 结果混在一张表里，导致 `MoGe`/`SC+MoGe` 低约 1°。
  现已全部统一到 512 的 `seeclear_base_512` 重跑结果。

## 结果

| object | n | MoGe | SC+MoGe | PoPPY | SC+PoPPY |
|---|---:|---:|---:|---:|---:|
| bird-back | 3 | 35.29 | 36.55 | 32.34 | 37.49 |
| cat-back | 3 | 27.32 | 24.54 | 21.79 | **19.88** |
| cat-front | 3 | 28.22 | 26.66 | **20.99** | 24.06 |
| hemi-sphere-big | 3 | 51.92 | 48.24 | 70.65 | 50.60 |
| hemi-sphere-small | 3 | 47.43 | 45.28 | 69.30 | **29.12** |
| tiny-cup-edges | 3 | 22.80 | 26.61 | 15.91 | **15.00** |
| tiny-cup | 3 | 20.41 | 20.97 | 13.86 | **12.59** |
| **ALL** | 21 | 33.34 | 32.69 | 34.98 | **26.96** |

配对检验：
- `SC+MoGe − MoGe = −0.65°`（sd 4.32，t = −0.69，13/21 帧变好）→ **SeeClear 单独使用不显著**
- `SC+PoPPY − SC+MoGe = −5.73°`（sd 8.15，t = −3.22，15/21 帧变好）
- `SC+PoPPY − PoPPY = −8.02°`（sd 16.92，t = −2.17，15/21 帧变好）
- `SC+PoPPY − MoGe = −6.38°`（sd 8.43，t = −3.46，18/21 帧变好）

## 关键发现

0. **SeeClear 单独使用没有显著收益**：`SC+MoGe − MoGe = −0.65°`（t = −0.69，
   13/21 帧变好）。物体间有正有负：cat-back 27.3→24.5、hemi-big 51.9→48.2，
   但 bird 35.3→36.6、tiny-cup-edges 22.8→26.6。**收益来自 SeeClear 初始化与
   偏振物理优化的交互，而不是“不透明化后 RGB 法线模型直接变好”。**
   这 21 帧上，mask 内部（腐蚀 4 px）GT 法线的 Stokes 残差比 MoGe 低 **2.94×**
   （21/21 帧），所以偏振项本身有明确信号；信号强弱见 `physics_fit_base_erode4.csv`。
1. **小半球是最大收益**：MoGe 47.4 / SC+MoGe 45.3 / PoPPY 69.3 →
   SC+PoPPY **29.1**。三帧一致（29.27 / 28.87 / 29.23），不是单帧偶然。
   base 法线在 mask 内的方向离散度只有 **3.9–4.4°**（近似常量场），
   SeeClear 把它生成成有明暗渐变的橙色圆顶，MoGe 因此能给出曲率，物理项再修正。
2. **大半球收益有限**：SC+PoPPY 50.6，≈ MoGe 51.9 / SC+MoGe 48.2；
   纯 PoPPY 反而崩到 70.6。SeeClear 在这里主要起“防止物理优化跑飞”的锚定作用。
3. **bird-back 是主要失败模式**：SC+PoPPY 37.5 vs PoPPY 32.3；
   两帧从 29/28 恶化到 46.6/45.3，另一帧从 39.6 改善到 20.6。帧间方差极大，
   说明单种子 SeeClear 的生成质量不稳定，物理项会在错误外观上找到低残差分支。
4. **物理残差不能做选择器**：用最终 Stokes 残差在 `PoPPY` / `SC+PoPPY` 之间选，
   得到 31.68°，低于固定 PoPPY 34.98，但远差于固定 SC+PoPPY 26.96；
   3 帧大半球都因为“错误分支残差更低”而选错（残差 0.0013 vs 0.0069，
   误差却是 70.5 vs 50.1）。三路 oracle 是 24.55°。
5. **base 法线离散度是一个可用的门控信号**：半球 < 8°，其他物体 15.5–30.2°。
   可以用它决定“是否启用 SeeClear 分支”，但不能解决 bird 的种子级失败。
6. **离线选择实验（只用无 GT 信号）**：
   - 规则：base 法线离散度 < 10° → 直接用 `SC+PoPPY`；
     否则用 `PoPPY` / `SC+PoPPY` 中法线场 curl（可积性误差）更小的那个。
   - 结果：**25.24°**，接近三路/四路 oracle 24.55°，优于固定 `SC+PoPPY` 26.96°。
   - 注意：单纯按 curl/平滑度选会在大半球上选错——错误分支更平、更“可积”。
     必须先有“base 是否退化”的门控，curl 只在有真实结构的帧上有效。
   - 代价：非退化帧要同时跑两个分支（2× 计算）。
   - 该规则在 21 帧上选出：6 个半球帧全部 `SC+PoPPY`；其余 15 帧选
     `SC+PoPPY` 2 帧、`PoPPY` 13 帧。
   - 分层：非半球 15 帧 **19.39°**（固定 PoPPY 20.98°、固定 SC+PoPPY
     21.80°）；半球 6 帧 39.86°（固定 PoPPY 69.97°）。**收益主要来自
     离散度门控，curl 只在结构化帧上再贡献约 −1.6°。**
   - 注意 `physics_fit_base_erode4.csv` 的 ratio 与 PoPPY 收益在 21 帧上
     负相关（Spearman −0.55）：ratio 最高的 6 个半球帧反而恶化 +18–23°。
     只看 15 个结构化帧才转为弱正相关（+0.20）。**ratio 衡量“有多少信号”，
     不衡量“初始化对不对”，不能单独当置信度。**

## Caveat

- 每个物体只有 3 帧、SeeClear 只用了 seed 42；bird 的方差说明需要多种子。
- 这是 test-time pipeline，不是“反传到 SeeClear”。SeeClear 在 P1 中完全冻结。
- 绝对分数不能与 TransSfP 的 17.22° 比（零样本、单色输入、无置信度）。
- 与 299 帧全量 SeeClear+MoGe（raw 26.52，原生分辨率 eval）相比，这 21 帧本身更难（MoGe 33.34）。

## 下一步

1. P2：每帧生成 K 个 SeeClear 种子，比较“偏振分数 / 法线离散度 / 分支一致性”
   与 GT 法线误差的排序能力。若排序可靠，用筛选替代反传；若不可靠，
   反传目标必须加 trust-region / teacher 蒸馏。
2. 用 PPP 彩色偏振玻璃瓶（21 帧，带 GT 前表面法线）做同样的四路对比，
   验证在真实彩色、透明玻璃上的收益。
3. 门控：base 法线离散度 < 10° 时启用 SeeClear 分支；其余走 PoPPY。

## Artifacts

- `fourway_512.csv`：四路逐帧误差（统一 512 口径）
- `selection_metrics.csv`：逐帧四路误差、离散度、curl、选择结果
- `physics_fit_base.csv` / `physics_fit_base_erode4.csv`：GT vs MoGe 的 Stokes 拟合残差
- 复现：`python -I /mnt/workspace/baselines/tools/analyze_transsfp_selection.py`
