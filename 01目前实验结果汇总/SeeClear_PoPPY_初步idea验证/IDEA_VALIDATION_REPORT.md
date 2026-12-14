# 透明物体法线：SeeClear + MoGe-2 + 可微偏振物理验证报告

日期：2026-12-14。GPU：A10 24G。所有误差为物体 mask 内的平均角误差
（度，越小越好）。除特别说明外，所有对比都从保存的 normal npz 用同一 mask 重算。

---

## 0. 结论摘要

1. **你的 pipeline 方向是成立的，但“直接反传”目前没有证据支持。**
   在 TransSfP 21 帧 pilot 上：
   - SeeClear 单独 + MoGe：32.69°，对比 MoGe 33.34°，**−0.65°（t = −0.69，不显著）**；
   - PoPPY 单独：34.98°，比 MoGe **更差 +1.64°**；
   - **SeeClear 初始化 + PoPPY：26.96°**，比 MoGe 低 **6.38°（t = −3.46，18/21 帧变好）**。
2. **收益不是“不透明化让 RGB 法线模型直接变好”，而是 SeeClear 与偏振优化的强交互。**
   SeeClear 改变了 MoGe 的法线场/优化盆地，PoPPY 再做局部修正；两者单独都不行。
   这个结论目前只建立在 21 帧、每个物体 3 帧、单 seed 上，必须谨慎。
3. **偏振残差不能单独当置信度/选择器。** 错误分支的残差可以比正确分支更低；
   需要“base 法线离散度门控 + curl/可积性 + 分支一致性”的组合。
   在 P1 上，这个无 GT 规则得到 **25.24°**，接近四路 oracle **24.55°**；
   但它不能直接迁移到 PPP（25.46° vs 固定 SC+PoPPY 24.70°），阈值需按数据校准。
4. **PPP 彩色玻璃瓶上，SeeClear 是主力，物理项增益有限。** MoGe 33.93°；
   PoPPY 单独 31.20°（−2.73°，19/21）；**SeeClear+MoGe 25.54°（−8.39°，
   21/21 帧）**；SeeClear+PoPPY 24.70°（−9.23°，21/21），但相对
   SeeClear+MoGe 只有 **−0.84°（t = −1.35，11/21，不显著）**。这与 PPP 的
   弱物理判别力一致：mask 内部 GT 法线的 Stokes 残差只比 MoGe 低
   **1.11×**（TransSfP 是 **2.94×**），边界像素甚至反过来偏向 MoGe。
   transmission-aware / per-channel 模型仍是扩大 PPP 收益的主要方向。
5. **建议**：短期用“K 个 SeeClear 样本 + 无 GT 选择 + 置信度校准”，不要反传；
   中期把 forward model 换成 transmission-aware / per-channel eta，并训练一个
   置信度头；反传只应在 P2 证明偏振分数能排序之后，用 LoRA + trust region +
   教师蒸馏来做。

---

## 1. 原始 idea 与要验证的问题

目标 pipeline：

```
透明物体 RGB ──SeeClear 生成式不透明化──► 不透明图
      │                                      │
      │                                      ▼
      │                              MoGe-2 / RGB 法线模型
      │                                      │
      │                                      ▼
      └──────── 实际偏振 ──────► 可微偏振物理模型（PoPPY 类）
                                             │
                                             ▼
                             预测偏振 vs 实际偏振（置信度加权）
                                             │
                                             ▼
                              反传，更新 SeeClear（LoRA/轻量适配器）
```

把它拆成三个可独立验证的问题：

- **Q1**：SeeClear 的不透明化，是否让 RGB 法线模型在透明物体上更准？
- **Q2**：偏振物理一致性，是否能识别/修正错误法线？残差能否当置信度？
- **Q3**：偏振损失能否作为 SeeClear 的监督信号（选择或反传）？

两个核心风险：

- **二义性**：偏振只约束方位角 + DoLP，前/后表面、凹/凸分支可给出相近 Stokes；
  错误分支的残差可能更低。
- **模型失配**：PoPPY 的 forward model 假设不透明电介质表面（Fresnel 镜面 +
  漫反射）；透明玻璃的观测偏振包含透射光，前表面反射只是其中一部分。
  TransSfP 的物体更接近“表面反射主导”，PPP 的绿色玻璃瓶则不是。

---

## 2. 数据与实现

### 2.1 TransSfP pilot（灰度偏振，有 GT 前表面法线）

- `datasets/TransSfP_poppy_pilot_512`：7 个物体 × 3 帧 = 21 帧，512×512。
- 4 个偏振角 `pol000/045/090/135`，GT front-surface normal，物体 mask。
- 原始 TransSfP 是灰度偏振，复制到 RGB 三通道；因此没有彩色/色散信息。
- 选帧按序列 25/50/75 分位，不按误差挑帧。

### 2.2 PPP 彩色玻璃瓶（RGB 偏振，有 GT 前表面法线）

- 来源：PPP（Polarimetric Pose Prediction, ECCV 2022），
  `Polarimetric/glass_green_bottle`，CC-BY-NC。
- 完整 `PPP.zip` 约 82 GB，超出磁盘；用 HTTP Range（`remotezip`）只抽取
  绿玻璃瓶，得到 21 帧，覆盖不同姿态。
- 原始 612×512；以可见物体 bbox 为中心裁 384×384，再缩放到 512×512。
  物体约占 512×512 的 4%（约 1.1 万像素）。
- 每个通道独立计算 Stokes：`I=I0+I90, Q=I0−I90, U=I45−I135`。
  PPP 每帧 RGB 三通道的 DoLP（21 帧平均）约为 **R 0.264 / G 0.181 / B 0.308**；
  绿色通道明显更低、更暗。当前 forward model 用单一 `eta=1.5`、无颜色/色散，
  三通道共用一套 Fresnel 参数。4 帧抽样上，GT 相对 MoGe 的残差优势也是
  分通道的（R 1.25× / G 1.23× / B 1.13×），说明蓝通道的判别力最弱；
  分通道参数/色散是合理的改进方向，但它不是当前误差的主因（见 3.2）。

### 2.3 PoPPY 的 test-time 优化到底在优化什么

不是训练网络。对每一帧，固定 SeeClear/MoGe 权重，优化：

- 逐像素 `Ls`（镜面源项），`Ld = I_obs − Ls`；
- 后半程逐像素 `normal_offset`；
- 可选逐像素 `image_offset`（lr 1e-5，会改变 MoGe 的输入）。

损失是 Stokes `(I,Q,U)` 的 L1（`polarization_physics_loss_Lopt`），
只在 mask ∩ DoLP≤1 ∩ 0.01<I≤1 的有效像素上算。100 步 Adam，约 2 分钟/帧。
所以 P1/P2 目前验证的是**前向 + 筛选 + test-time 修正**，不是反传到 SeeClear。

成本对照（A10，512×512）：SeeClear 10 步生成 **0.9–1.6 s/图**
（`seeclear_timing.json`），MoGe 前向约 1 s，PoPPY 100 步约 **124 s/帧**。
也就是说物理修正占了整个 pipeline 98% 以上的时间；K 个种子全部跑 PoPPY
会很贵，**先用便宜的 prior 残差/几何分数筛到 top-2 再优化**是必要的。

### 2.4 评估口径

- 角误差：`arccos(<n_pred, n_gt>)`，在物体 mask 内取平均。
- 早期版本曾把原生 1232×1028 的 eval 与 512 的结果混表；本报告已统一重跑
  `seeclear_base_512`，四路都在 512、同一 mask 下评估。

---

## 3. 实验结果

### 3.1 P1：TransSfP 四路对比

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

| 对比 | Δ (度) | sd | t | 变好帧数 |
|---|---:|---:|---:|---:|
| SC+MoGe − MoGe | −0.65 | 4.32 | −0.69 | 13/21 |
| SC+PoPPY − SC+MoGe | −5.73 | 8.15 | −3.22 | 15/21 |
| SC+PoPPY − PoPPY | −8.02 | 16.92 | −2.17 | 15/21 |
| SC+PoPPY − MoGe | −6.38 | 8.43 | −3.46 | 18/21 |

解读：

- **SeeClear 单独没有显著收益。** 物体间正负都有：cat-back 27.3→24.5、
  hemi-big 51.9→48.2，但 bird 35.3→36.6、tiny-cup-edges 22.8→26.6。
- **PoPPY 单独也不可靠。** 半球上从 48–52 崩到 69–71；纯 PoPPY 总体更差。
- **联合才有效。** 小半球 45.3→29.1（三帧一致 29.27/28.87/29.23）；
  cat-back 24.5→19.9；tiny-cup 21.0→12.6。
- **bird 是主要失败模式。** SC+PoPPY 37.5 反而比 PoPPY 32.3 差；两帧从
  29/28 恶化到 46.6/45.3，另一帧从 39.6 改善到 20.6。单 seed 的 SeeClear
  生成质量不稳定，物理项会在错误外观上找到低残差分支。

### 3.2 物理模型与数据的匹配度（关键诊断）

对每帧，固定法线，只拟合逐像素 `Ls`（100 步），比较 GT 法线与 MoGe 法线的
Stokes L1 残差。用 mask 腐蚀 4 px 排除边界像素：

| 数据集 | GT 残差 | MoGe 残差 | 比值（MoGe/GT） | GT 更好的帧 |
|---|---:|---:|---:|---:|
| TransSfP pilot | 0.0190 | 0.0369 | **2.94×** | 21/21 |
| PPP 玻璃瓶 | 0.0329 | 0.0366 | **1.11×** | 19/21 |

- TransSfP 上偏振项有很强的判别信号，解释了为什么物理优化能起作用。
- PPP 上信号只剩 1.11×，且不同帧从 0.92× 到 1.40× 波动；**边界像素更夸张**：
  如果不腐蚀 mask，MoGe 反而在 18/21 帧拟合得比 GT 更好（0.88×）。
  边界像素不遵守不透明表面模型（轮廓/透射/混合），所以任何包含边界的
  残差选择器都会被带偏。
- 结论：不是“PPP 上物理模型完全反了”，而是**判别力弱 + 边界不可信**。
  直接拿 PPP 的 Stokes 残差做反传监督，梯度会被边界和透射成分主导。
- 组间对照更能说明机制：6 个半球帧的内部比值高达 **5.8–6.4×**，但 PoPPY
  单独反而恶化 **+18 到 +23°**；其余 15 帧比值 **1.3–3.0×**，PoPPY 单独
  多为 **−4 到 −9°**（bird_027 是 +1.1 的例外）。也就是说，**物理项有信号，
  但 base 是常量场时梯度进入了错误分支**；SeeClear 的作用是提供结构化初始化，
  让同一个物理项落在正确的盆地。这解释了 3.1 中“单独都不行、联合才有效”的交互。
- 反过来，**SeeClear 并不总是让物理残差更低**：`SC+MoGe` 的内部平均比值是
  **3.08×**，比 MoGe 的 2.94× 还差；分物体看，cat / tiny-cup_031/046 上
  SeeClear 更一致、误差也更低，bird / tiny-cup-edges 上则更差；半球上残差
  略差但几何结构正确。所以 SeeClear 提供的是“几何盆地”，不是“更低的物理
  残差”——这也是为什么必须做按帧选择，而不能无条件启用 SeeClear。
- **残差比值不能当“要不要跑物理优化”的置信度**：21 帧上 Spearman
  `ρ(log ratio, PoPPY 收益) = −0.55`——信号越强，PoPPY 反而越容易崩，
  因为 5.8–6.4× 的帧恰好是 base 退化的半球；只看 15 个结构化帧，
  `ρ = +0.20`（对 `SC+PoPPY` 收益 `+0.42`），方向才对但仍很弱。
  决定收益的是 **base 初始化是否非退化**，不是可用的偏振信号有多强。

### 3.3 无 GT 的分支选择

- 门控：base 法线在 mask 内的方向离散度。半球 **3.9–7.7°**（近似常量场），
  其他物体 **15.5–30.2°**。
- 规则：离散度 < 10° → 固定用 `SC+PoPPY`；否则在 `PoPPY` / `SC+PoPPY`
  中选法线场 curl（可积性误差）更小的。
- 结果：**25.24°**，固定 SC+PoPPY 26.96°，四路 oracle 24.55°。
- 分层看：非半球 15 帧上规则 **19.39°**（固定 PoPPY 20.98°、
  SC+PoPPY 21.80°），curl 只在 2 帧翻到 SC+PoPPY，贡献约 −1.6°；
  半球 6 帧上**全部门控到 SC+PoPPY**（39.86°，固定 PoPPY 会到 69.97°）。
  也就是说**门控贡献了大部分收益，curl 是锦上添花**。
- 重要：curl 单独会把大半球选成 PoPPY（错误分支更平、更“可积”），
  必须先有离散度门控。
- **两分支的法线夹角是一个可靠的“可靠性”信号，但不是选择器**：21 帧上
  `mean angle(PoPPY, SC+PoPPY)` 与两分支误差差的绝对值 Spearman **0.82**
  （p<0.001）。夹角 < 10° 的 7 帧（tiny-cup / tiny-cup-edges）两条路误差
  几乎相同（|Δ|≤2.1°），选错也无所谓；夹角 > 24° 的帧（半球、bird）则
  可能一边崩掉。但“哪边对”与夹角无关（SC 更好时 21.1° vs PoPPY 更好时
  20.9°），所以夹角只能用来判断“这个样本/这一帧是否可信、要不要多采几个
  seed”，不能替代带方向的判据。

### 3.4 PPP：四路对比

21 帧、512、同一 mask 从保存的 normal npz 重算。完整逐帧见
`results/ppp_bottle_poppy_pilot/fourway_metrics.csv`。

| 方案 | 平均误差 | 相对 MoGe | 变好帧数 | t |
|---|---:|---:|---:|---:|
| MoGe | 33.93 | — | — | — |
| PoPPY | 31.20 | −2.73 | 19/21 | −4.86 |
| **SC+MoGe** | **25.54** | **−8.39** | **21/21** | **−4.51** |
| **SC+PoPPY** | **24.70** | **−9.23** | **21/21** | **−4.94** |

配对检验：

| 对比 | Δ（度） | sd | t | 变好帧数 |
|---|---:|---:|---:|---:|
| PoPPY − MoGe | −2.73 | 2.58 | −4.86 | 19/21 |
| SC+MoGe − MoGe | −8.39 | 8.53 | −4.51 | 21/21 |
| SC+PoPPY − SC+MoGe | −0.84 | 2.83 | −1.35 | 11/21 |
| SC+PoPPY − PoPPY | −6.50 | 9.72 | −3.06 | 19/21 |

- **SeeClear 是 PPP 上的主力**：21/21 帧变好；原始误差 38–41° 的 5 帧降到
  12–29°，原本 27–29° 的帧只降 1–2°。目视确认 SeeClear 把深色玻璃瓶补成了
  形状合理的黄色不透明瓶，不是数据泄漏。
- **物理项在 SeeClear 之上增益不显著**：−0.84°、11/21。它在少数帧有用
  （300282 25.14→23.76、300424 28.18→24.95、300469 30.44→26.78、
  500335 40.74→29.55），在另一些帧变差（2000026 26.66→28.13、
  2000111 25.85→27.39、2000195 27.49→28.04）。
- 按亮度分层：7 个深色帧（I<0.15）PoPPY 平均 **+4.45°**、14 个亮色帧
  **+1.88°**；在 SeeClear 之上，深色帧仍 **+3.28°**、亮色帧 **−0.38°**。
  物理解释：深色玻璃的透射/背景占比高，偏振信号更“像”表面反射；亮帧的
  弱信号更容易被边界/噪声带偏。
- **无 GT 选择规则不能直接迁移**：PPP 的 base 离散度 23.2–32.5°，门控从不
  触发，只剩 curl 判据；结果 25.46°，差于固定 SC+PoPPY 24.70°。
  1900178、1900220 两帧 curl 选了 PoPPY，误差从 26.5/30.0 恶化到 35.5/37.3。
- mask 腐蚀 4 px 后结论一致：base 31.76、PoPPY 29.03、SC+MoGe 23.37、
  SC+PoPPY 22.52；SC+PoPPY − SC+MoGe = −0.84°（t = −1.31，11/21）。

### 3.5 P2：多种子 SeeClear 的偏振分数排序

**未执行**（按最新指示，PPP 四路跑完后不再启动新实验）。原计划：每帧生成
8 个 SeeClear 种子，用 prior / PoPPY 残差（原始、按强度归一化、DoLP 加权）
排序，与最终 GT 误差做 Spearman，回答“选择能否替代反传”。脚本
`baselines/tools/ppp_seed_ranking.py` 已修好、支持增量写 CSV，并做过 smoke
test，可随时续跑。因此 Q3 的“选择”目前只有 P1 的离线证据（3.3），没有
种子级验证；PPP 上 3.4 的迁移失败也说明选择规则需要按数据校准。

---

## 4. 对原始 idea 的判定

### Q1：SeeClear 是否让 RGB 法线更准？

**分数据：TransSfP 上不显著，PPP 真实玻璃上很强。** TransSfP 上 −0.65°
（t = −0.69，不显著），且物体间有正有负；PPP 彩色玻璃瓶上
**SeeClear+MoGe 25.54° vs MoGe 33.93°，−8.39°（21/21 帧变好，t = −4.51）**。
所以“透明图 → 不透明图 → RGB 法线”不是普适增益，但在**真实、深色玻璃**
（MoGe 原始输入误差本来就 >30°）上可以是主要收益来源；在灰度、结构本来
就可见的合成物体上则几乎无效。

### Q2：偏振一致性是否能识别/修正法线？

**能提供信号，但不能单独当置信度。** TransSfP 内部残差对比 2.94×，说明物理项
方向正确；但：

- 逐像素 `Ls` 自由度很大，残差可以被吸收；
- 分支二义性使错误解残差更低（大半球 PoPPY 崩到 70°）；
- PPP 上信号弱（1.11×）且边界反向；物理项加在 SeeClear 之上只有 −0.84°
  （t = −1.35，11/21，不显著），与弱判别力一致；
- 所以残差选择在 P1 上失败（31.68°，远差于固定 SC+PoPPY 26.96°）。
- 注意：目前的 PoPPY 优化用的是**无权 L1**；置信度加权版本还没有跑。
  但既然原始残差本身不可靠，权重不应直接取残差，而应来自校准过的
  confidence head（见 5B）。

### Q3：能否用偏振损失反传 SeeClear？

**目前不建议直接反传。** 理由：

1. **梯度方向在部分物体上是错的**：半球上残差更低的解是错误分支；反传会强化它。
2. **生成器可以“作弊”**：改变颜色/明暗/高光即可降低 Stokes 残差，而不改善法线；
   逐像素 `Ls` 和 `image_offset` 进一步放大这种自由度。
3. **透明/彩色模型失配**：PPP 上边界像素甚至更偏好 MoGe；反传会被透射成分主导。
4. **计算与可微性**：SeeClear 是 10 步 latent diffusion + mask refiner，当前输出
   uint8；反传需要保留 float、穿过 UNet/采样器，显存和方差都很大。
5. **单样本高方差**：bird 的 seed 间差异说明单张样本的梯度不可信。

**如果一定要反传，最小可行设计**：

- 只在 `SC+PoPPY` 已被证明有效的物体/帧上开梯度（用离散度门控 + 一致性筛选）；
- LoRA 只挂在 SeeClear 的 decoder/轻量 adapter，冻结 UNet 主体；
- 损失 = 置信度加权偏振一致性 + **强锚定**（对原 SeeClear 输出/原图做 trust region）
  + 法线场平滑/可积性 + `Ls≥0, Ld≥0` 等物理约束；
- 用 K 个样本的期望/REINFORCE 或 straight-through，而不是单样本反传；
- 用“选中的好样本”做教师蒸馏（supervised distillation），比直接物理梯度稳。

---

## 5. 改进建议（按优先级）

### A. 立即可做：把 SeeClear 当“采样先验”，不当“可微前端”

1. 每帧生成 K=8 个 SeeClear 样本；
2. 用无 GT 分数筛选：base 离散度门控 → curl/可积性 → 分支一致性/多尺度一致性；
3. 只对筛选后的样本跑 PoPPY（省算力）；或先跑便宜的 prior 分数，再对 top-2 跑优化；
4. 缓存 K 个样本和分数，后续做蒸馏/分析。

P1 的 25.24° 已接近 oracle，说明这条路在 TransSfP 上比反传更稳。但 PPP 上
同一规则（25.46°）反而差于固定 SC+PoPPY（24.70°），说明门控/curl 阈值
**不能跨数据硬编码**，需要按数据域校准或换成学习到的置信度分数。

### B. 置信度：不要用原始残差，训练一个校准头

- 特征：DoLP、强度、残差、局部残差方差、base 离散度、curl、两分支法线夹角、
  多尺度/多帧一致性；
- 监督：TransSfP/PPP 的 GT 法线 → 每像素角误差或“是否正确”标签；
- 输出：per-pixel confidence，用于加权 Stokes loss 和样本选择；
- 注意：这会引入 GT 监督，但只是校准，不是重训练 SeeClear。

### C. 物理模型：transmission-aware + 颜色

1. 观测 Stokes 拆成 `S_obs = S_surface + S_transmitted`；用背景/邻域估计
   透射项的低频分量，或显式建模折射/内部多次反射；
2. 每个颜色通道独立的 `eta`（或 Cauchy 色散），当前 R/G/B DoLP 差异达 1.5–1.7×；
3. 保留多个分支假设（前/后表面、凹/凸），用多帧/多视角一致性消歧，而不是
   单帧 argmin；
4. 边界像素单独处理/降权，不要把轮廓混合像素当表面。

### D. 反传/微调（在 P2 通过之后）

- 先做“选择 + 蒸馏”：用筛选出的好样本微调 LoRA，目标 = 生成更像好样本的
  opacification；这避开了物理梯度的高方差；
- 再做“物理 + 锚定”的 trust-region 微调；监控与预训练 SeeClear 的偏差；
- 评估时要看：法线精度、生成图像质量/多样性、跨物体泛化、以及是否把
  SeeClear 推离自然图像流形。

### E. 评估协议

- 每物体至少 10–20 帧、多种子；报告 mean/median、per-object、失败率；
- 分开报告 mask 内部 vs 边界（PPP 的边界会改变结论）；
- 与 TransSfP 的全量结果对比时注意输入/分辨率/评估口径不同，不能直接比绝对值。

---

## 6. 产物与复现

| 内容 | 路径 |
|---|---|
| P1 四路结果 | `results/transsfp_poppy_pilot/fourway_512.csv` |
| P1 选择结果 | `results/transsfp_poppy_pilot/selection_metrics.csv` |
| P1 报告 | `results/transsfp_poppy_pilot/P1_SEECLEAR_REPORT.md` |
| 物理拟合诊断 | `baselines/tools/diagnose_physics_fit.py`，`results/*/physics_fit_base*.csv`、`physics_fit_scbase_erode4.csv` |
| PPP 四路 | `results/ppp_bottle_poppy_pilot/fourway_metrics.csv`（及 `_erode4.csv`）、`frame_stats.csv` |
| 浓缩版文档 | `results/初步idea验证.md` |
| PPP 数据 | `datasets/PPP_glass_bottle_512/` |
| P2 多种子（未执行） | `results/transsfp_seed_study/`（脚本已就绪） |
| SeeClear 输入准备 | `baselines/tools/prepare_ppp_seeclear_inputs.py`、`seeclear_transsfp/prepare_seeclear_inputs.py` |
| PoPPY 四路脚本 | `baselines/tools/run_ppp_poppy.sh`、`run_seed_study.sh` |

复现要点：

```bash
# P1 四路（GPU，约 90 分钟）
bash baselines/tools/run_ppp_poppy.sh   # PPP 版本；TransSfP 用对应脚本
# 物理拟合诊断（CPU，约 8 秒/帧）
python -I baselines/tools/diagnose_physics_fit.py \
  --data datasets/TransSfP_poppy_pilot_512 \
  --normals_dir results/transsfp_poppy_pilot/base \
  --out results/transsfp_poppy_pilot/physics_fit_base.csv --steps 100 --erode 4
```

---

## 7. Caveats

- 21 帧 pilot，每物体 3 帧；P1 的联合收益需要更多帧/物体复核。
- SeeClear 只用了 seed 42；bird 的 seed 方差说明单样本结论不可靠。P2 多种子
  实验按指示未执行，种子级稳定性尚未量化。
- 无 GT 选择规则（离散度门控 + curl）只在 TransSfP 上验证过；PPP 上差于
  固定 SC+PoPPY，跨数据迁移需要重新校准。
- 绝对误差不能与 TransSfP 论文的 17.22° 直接比：零样本、灰度输入、无置信度、
  无训练。
- PPP 的 512 预处理经过裁剪+Lanczos/双线性缩放；边界诊断对预处理敏感，
  已在报告中单独标注。
- 当前 PoPPY 的 `image_offset` 会改变 MoGe 输入，尚未做“只 normal、不 image”
  的消融；联合收益中 image_offset 的贡献待分离。
