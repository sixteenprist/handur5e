# 物体扩展方式评审：box/sphere → 形状条件单权重

> 日期：2026-12-11
> 范围：当前 Phase 1 形状抽象、最终“专家蒸馏 + 形状位”方案、对象池历史。
> 性质：文献与规范性分析；未运行新实验，未改代码。
> 结论先行：作为“已知基元 + oracle 形状位”的受控研究，方式**合理且工程规范**；作为“通用物体扩展/通用抓取”的方法论，**不够标准**，主要缺混合形状验证、未见尺寸/形状评估和标准 mixed training 基线。

## 1. 当前做法（事实）

- `mdp/object_geometry.py`：把 box/sphere 的表面距离、表面向量、表面偏移集中为接口；`OBJECT_KIND/OBJECT_SIZE` 进程级切换；box 路径逐位不变。
- 环境：一次进程只跑一种形状。方块从零 + 自动课程 + 延迟鲁棒化；球从方块专家续训，再做延迟鲁棒化与随机位姿微调。
- 最终：两个专家 → 与部署扰动同顺序的增广 BC 数据（15 场景，90 万样本）→ 112 维学生（111 + 1 维形状位）；学生不做 PPO 微调。
- 评测：单形状环境分别 200 集，严格口径（提≥8cm + 0.5s 力门控 + 漂移）+ 17 场景部署矩阵；专家逐项对照。
- 对象池（每环境两物体、逐集随机激活）已移除；失败在池-球重置分布，不是形状抽象本身。
- 关键假设：**形状已知（oracle bit）、尺寸固定、一次只有一个物体、无感知闭环**。

## 2. 定位

更准确的定位是：

**“基元形状族（box/sphere）上的 oracle 形状条件单策略 + specialist-to-generalist 蒸馏”**

不是：

- 通用物体抓取（universal / object-agnostic dexterous grasping）；
- 开放世界对象泛化；
- 视觉/点云驱动的形状泛化。

这一定位与当前代码能力一致，也与论文证据边界一致。

## 3. 与开源项目/论文对照

| 路线 | 代表工作/项目 | 对象输入 | 训练方式 | 泛化验证 |
|---|---|---|---|---|
| 单物体 + 域随机化 | Isaac Lab、IsaacGymEnvs、DeXtreme | 固定物体 + 质量/摩擦/尺寸 DR | PPO | 同物体、扰动条件 |
| 多物体点云/视觉 | UniDexGrasp、UniDexGrasp++、DexArt、ManiSkill | 点云 / RGB-D | RL + 课程 + teacher-student / generalist-specialist | 未见过物体/类别 |
| 大规模/多物体/生成式 | OmniDex、OpenDexGrasp、DexGraspFlow、MoDex、DexGraspNet | 点云/几何/语言 | 生成模型/大规模数据 + 执行策略 | 数千~数万未见物体、杂乱场景、跨本体 |
| 大规模对象 PPO | Dr. Grasp-RL（2026） | 约 400 物体训练 | PPO + 时间反向课程 | 2 万+ 未见物体 |
| 任务 ID / 形状 ID 条件 | 多任务 RL 常见做法；**本工作** | 任务 one-hot / 1 维形状位 | 专家 + 蒸馏 / 多任务 | 已知任务/形状 |
| 双物体对象池 | 本工作历史 | 两物体逐集激活 | PPO 混合 | 失败，已移除 |

与本项目最直接相关的三个点：

- **UniDexGrasp（CVPR 2023，arXiv 2303.00938）**：点云观测 + 目标条件策略 + 物体课程 + **teacher-student 蒸馏**。你的“专家→学生”与它同源，但它用点云和 oracle 状态，不是 1 维形状位。
- **UniDexGrasp++（ICCV 2023，arXiv 2304.00464）**：几何感知课程 + **迭代 generalist-specialist learning（GiGSL）**，在数千物体上训练/测试（训练 85.4%、测试 78.2%）。你的“每形状专家→蒸馏学生”是它的极小规模简化版，思路上被认可。
- **DexArt（CVPR 2023，arXiv 2305.05706）**：铰接物体 + 点云 + RL，强调未见物体泛化。
- **DeXtreme（ICRA 2023，arXiv 2210.13702）**：Isaac Gym + Allegro，单物体重定向，强调域随机化与 sim-to-real。
- **2026 年趋势**：Dr. Grasp-RL（arXiv 2611.29610）、MoDex（CoRL 2026，arXiv 2610.23888）、OmniDex（arXiv 2610.11194）、OpenDexGrasp（CoRL 2026，arXiv 2609.18117）、DexGraspFlow（arXiv 2610.26962）等，核心是**大规模对象、点云/视觉/语言、生成式抓取与跨本体**，不是双基元 + 形状位。

## 4. 合理且规范的部分

1. **形状抽象局部化**：几何公式集中，box 路径逐位不变；固定种子快照 + 100 集验收验证。
2. **进程级单形状**：训练/评测简单、可控，避免混合场景的重置耦合；部署一次一个物体，与真机一致。
3. **专家→学生**：per-shape specialist + distillation 是标准范式；用部署扰动数据做增广 BC，接近 DAgger/扰动训练。
4. **严格口径 + 部署矩阵 + 专家对照**：比很多论文单指标评测更扎实，是当前工作的强项。
5. **删除对象池**：对象池不是标准做法；标准做法是“每 env 在 reset 时采样一个物体”，而不是同 env 停两件物体。移除是合理的。

## 5. 不够规范/不够标准的部分（按严重程度）

1. **形状位是常量条件，缺混合形状验证**
   评测时每进程 bit 恒为 0 或 1；策略可能忽略这 1 维。审稿人会问“怎么证明它用了形状位”。
   **最小补法**：200 env 混合 batch（一半 cube、一半 sphere，按 env 设 bit，单物体 spawn）；再加“打乱 bit / 去掉 bit”消融。

2. **只有两种形状、一个尺寸，没有 held-out**
   `OBJECT_SIZE` 支持变尺寸，但最终权重只在一个尺寸上训练/评测。
   **最小补法**：cube 半边长 0.025/0.035、sphere 半径 0.025/0.035，零样本 + 微调；最好再加质量/摩擦 DR。

3. **进程级全局几何，不支持 per-env 混合**
   `object_geometry` 用全局 `_KIND/_SIZE`；单形状进程没问题，但无法在同一 batch 让不同 env 用不同形状/尺寸，也无法做标准 mixed training。
   **规范做法**：kind/size 变为 per-env 张量；几何函数接收 per-env 参数；观测给形状/尺寸条件（bit 或参数向量）。

4. **缺少标准 mixed-shape 训练基线**
   对象池不是标准混合训练；标准做法是“每 env 一个物体，reset 时从形状分布采样”。
   **最小补法**：单物体 per-env 形状采样 + PPO（或专家初始化），与“专家+蒸馏”对比。

5. **1 维 bit 不可扩展到 N 形状**
   两形状用 0/1 可以；扩展圆柱、长方体、不同长宽比时，需要 one-hot + 连续尺寸/长宽比，或点云/形状 encoder。当前只支持各向同性 box + sphere，`object_geometry` 名称略宽，文档应写明“基元形状族”。

6. **尺寸没进观测，部署依赖 oracle 形状位**
   真机需要分类器；分类错误、尺寸估计误差未评估。论文必须明确 oracle 假设，不能外推为感知闭环。

7. **claim 容易过大**
   “一个权重支持方块和球”准确；“通用物体抓取/object-agnostic”不准确。
   建议措辞：**“oracle shape-conditioned single policy for a primitive family (box/sphere), with specialist-to-generalist distillation”**。

## 6. 最小补实验与改进优先级

- **P0（必须）**：混合形状 batch 评测 + 形状位消融。没有这个，“形状条件”主张不成立。
- **P0（必须）**：held-out 尺寸/形状评测（至少 ±5mm），报告零样本与微调。
- **P1（强烈建议）**：per-env 形状参数重构 + 单物体混合训练 baseline；对比“混合 PPO”和“专家+蒸馏”。
- **P1（强烈建议）**：论文对标 UniDexGrasp / UniDexGrasp++ / DexArt / Dr. Grasp-RL，明确差异：低维 oracle 条件、强部署评测，不是大规模点云泛化。
- **P2（加分）**：形状分类器误差注入、材质/质量/摩擦 DR、更多基元（圆柱/长方体）、真机。

## 7. 论文措辞建议

- 用 “primitive shape family” / “oracle shape condition” / “specialist-to-generalist distillation”。
- 避免 “universal”“object-agnostic”“general object grasping”。
- 明确三条边界：单物体场景、固定尺寸、oracle 形状位（部署需分类器）。
- 把对象池写成“失败的探索/消融”，不要写成方法贡献。
- 与 UniDexGrasp++ 的 generalist-specialist 对比时，强调规模差异（2 基元/固定尺寸 vs 数千物体/点云），不要暗示同等泛化。

## 8. 当前项目状态与保留想法

- 最终交付仍为 `best/grasp_v60_distilled_aug_pose.pt`；对象池代码已移除，从零/混合训练不作为最终方案。
- `ur5e_new` 复跑已暂停在 `model_4100`（无训练进程）；与旧从零尝试的对比结论：
  - 旧 attempt（`2026-10-11_11-44-05`）在 2000–2500 已推进课程并获得 `lift_success`，但到 8610 崩回；
  - 新 run 到 4100 仍在课程初始（far=0、prepose=1、gate=0.03、four_contact=0），无 `lift_success`，过载终止约 0.56；
  - 旧 run 配置不同（`gate_min_scale=1.0`、drill 命令、归档 reset 事件），且 v57 最终线是多次续跑；无 0–4100 的最终配方基线，不能判定为回归。
- 保留想法：若继续复跑，可在 6000–8000 观察 `lift_success`/课程触发；或做受控 A/B（旧配置）与 ≥10870 的同阶段对比。

## 9. 参考（截至 2026-12，已核对 arXiv 摘要）

- UniDexGrasp: CVPR 2023, arXiv:2303.00938.
- UniDexGrasp++: ICCV 2023, arXiv:2304.00464.
- DexArt: CVPR 2023, arXiv:2305.05706.
- DeXtreme: ICRA 2023, arXiv:2210.13702.
- Dr. Grasp-RL: arXiv:2611.29610.
- MoDex: CoRL 2026, arXiv:2610.23888.
- OmniDex: arXiv:2610.11194.
- OpenDexGrasp: CoRL 2026, arXiv:2609.18117.
- DexGraspFlow: arXiv:2610.26962.
- 其他开源/基准：Isaac Lab、IsaacGymEnvs、ManiSkill、Robosuite、Metaworld、RLBench、DexGraspNet（数据集）。
