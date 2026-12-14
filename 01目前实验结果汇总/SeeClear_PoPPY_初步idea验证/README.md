# SeeClear + MoGe-2 + 可微偏振物理：初步 idea 验证

日期：2026-12-14。两套数据各 21 帧：TransSfP（灰度偏振、合成物体）与
PPP 玻璃瓶（真实彩色偏振）。误差为 mask 内平均角误差（度）。

## 文件

- `初步idea验证.md`：浓缩版报告（结论、实验、改进建议、下一步）。
- `IDEA_VALIDATION_REPORT.md`：详细技术报告（含 PPP 四路与诊断细节）。
- `P1_SEECLEAR_REPORT.md`：TransSfP P1 专项报告。
- `tables/`：逐帧与汇总 CSV；`fourway_512.csv`（TransSfP 四路）、
  `selection_metrics.csv`（无 GT 选择）、`ratio_gain.csv`（残差比值 vs 收益）、
  `fourway_metrics*.csv`（PPP 四路）、`frame_stats.csv`（亮度/DoLP）、
  `*physics_fit*`（GT vs 预测的 Stokes 拟合残差）。
- `figures/`：代表性可视化（TransSfP 总览/分物体/逐帧散点；PPP 定性对比、
  局部放大、误差图、PoPPY 效果、SeeClear 网格）。

## 主要数字

TransSfP（21 帧）：MoGe 33.34 / SC+MoGe 32.69 / PoPPY 34.98 / **SC+PoPPY 26.96**。

PPP 玻璃瓶（21 帧）：MoGe 33.93 / PoPPY 31.20 / **SC+MoGe 25.54** /
**SC+PoPPY 24.70**；SC+PoPPY 相对 SC+MoGe 仅 −0.84°（不显著，11/21）。

## 结论摘要

- TransSfP：SeeClear 单独不显著，收益来自“SeeClear 初始化 + 物理优化”的交互。
- PPP：SeeClear 是主力（21/21 帧变好），物理项增益有限。
- 偏振残差不能单独当置信度/选择器；无 GT 选择规则在 PPP 上不能直接迁移。
- 暂不建议直接反传 SeeClear；建议“多样本 + 选择 + 置信度校准”，中期升级
  transmission-aware / per-channel 物理模型。
- 本阶段未做反传、未修改 SeeClear 权重；P2 种子级实验按指示未执行。
