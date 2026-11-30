# UR5e + 16 自由度灵巧手抓取（Isaac Lab）

> 基于 NVIDIA Isaac Lab / Isaac Sim 的桌面抓取项目：UR5e 机械臂 + 16 自由度灵巧手，
> 学习“接近 → 抓取 → 提起”的完整策略，并面向真机部署做延迟/滤波鲁棒化、部署裕度评测与
> 基元物体（方块/球）的形状泛化。

## 项目简介

本项目在 Isaac Lab 的 Manager-based 环境上训练 UR5e + 16 自由度灵巧手的抓取策略。任务要求机器人
从远处的起始位姿接近桌面上的物体，形成稳定夹持并把物体提离桌面。项目包含从零训练、自动课程、
延迟鲁棒化、部署裕度评测、物体形状抽象，以及“单形状专家 → 形状条件单权重”的完整训练链路。

仓库名与任务名保留了历史上的 “drill” 命名；当前任务对象为方块与球。旧的 drill 物体与命令已移除，
`drill_ur5e.py` 是 UR5e + 灵巧手的机器人资产，`drill_dropped` 是物体掉落终止函数名。

## 主要特点

- **与实机自由度对齐的动作空间**：6 维手臂（OSC 位置控制）+ 16 维独立手指。
- **接触门控奖励**：接近、四指接触、指腹贴面、指形、提起，配合对向力门控与稳定/漂移约束，
  避免“悬停骗分”和“没有夹住就给提起分”。
- **代码化自动课程**：远起 → 预备位 → 接触门 → 四指贴近门 → 奖励退火，单条命令从零推进。
- **部署导向的鲁棒化与评测**：延迟随机化训练；延迟、滤波、噪声、速率、组合场景的部署裕度矩阵。
- **物体形状抽象**：box / sphere 的表面距离、表面向量、对置轴与场景 spawn 统一抽象，方块路径逐位不变。
- **形状条件单权重**：先训练各形状专家，再用与部署一致的扰动数据做行为克隆，得到一个带形状位的
  单一网络；支持方块与球（球支持一定范围的随机位姿）。
- **完整文档**：接口合同、实验记录、代码详解与论文草稿。

## 任务与环境

| 项 | 说明 |
|---|---|
| 机器人 | UR5e 机械臂 + 16 自由度灵巧手 |
| 物体 | 方块与球（同尺寸基元） |
| 控制频率 | 策略 30 Hz，物理 240 Hz |
| 动作空间 | 6 维手臂 + 16 维手指，共 22 维 |
| 观测空间 | 关节位置/速度、上一步动作、物体相对位姿、手掌位姿、指尖表面向量、指尖接触力；多形状权重额外带 1 维形状位 |
| 奖励 | 接近 → 四指接触 → 指腹贴面/指形 → 提起；含对向力门控、漂移与动作惩罚 |
| 课程 | 远起、预备位、接触门、四指贴近门、奖励退火等自动推进 |
| 终止 | 物体掉落、越界、横向漂移超限、指尖过载、关节异常、超时 |

任务注册名为 `Template-Ur5e-Drillgrasp-v0`，可用 `scripts/list_envs.py` 查看。

## 目录结构

```
ur5e_drillgrasp/
├── source/ur5e_drillgrasp/ur5e_drillgrasp/
│   ├── assets/robots/drill_ur5e.py      # UR5e + 灵巧手 USD 资产配置
│   ├── utils/deploy.py                  # 部署扰动垫片与评测场景（eval/蒸馏共用）
│   └── tasks/manager_based/ur5e_drillgrasp/
│       ├── ur5e_drillgrasp_env_cfg.py   # 场景/动作/观测/奖励/终止/事件/课程配置
│       ├── mdp/                         # actions/observations/rewards/curriculum/events/
│       │                                # termination/object_geometry/object_pool/delay
│       └── agents/                      # PPO 配置与 σ 护栏
├── scripts/rsl_rl/                      # train / play / eval_final / eval_deploy / cli_args
├── scripts/analysis/                    # 专家数据采集与论文图生成
├── scripts/                             # list_envs / zero_agent / random_agent
├── docs/                                # 论文草稿、代码详解、图表与数据来源
├── CHECKPOINTS.md                       # 状态单一入口：版本/实验/结论/复现
├── DEPLOY_INTERFACE.md                  # 真机接口合同（观测/动作/频率/校准）
└── logs/                                # 训练与评测产物（gitignore；best/ 权重已入库）
```

## 安装与依赖

1. 按 Isaac Lab 官方指南安装 Isaac Sim / Isaac Lab，并使用其 Python 环境（conda 或 venv）。
2. 在仓库根目录安装本扩展（editable）：

   ```bash
   python -m pip install -e source/ur5e_drillgrasp
   ```

3. 资产路径：环境配置中的机器人/桌子 USD 使用本机绝对路径（见
   `ur5e_drillgrasp_env_cfg.py` 的 scene 配置）。换机器运行时需要把路径改为本地资产位置。
4. 验证安装：

   ```bash
   python scripts/list_envs.py
   ```

5. 训练/评测需要支持 Isaac Sim 的 NVIDIA GPU；默认脚本为 `--headless`，可在无显示器环境运行。

代码格式化（可选）：仓库包含 pre-commit 配置，安装 `pre-commit` 后运行 `pre-commit run --all-files`。

## 快速开始

以下命令均以仓库根目录为工作目录，使用安装了 Isaac Lab 的 Python 解释器；尖括号 `<...>` 为需要按
实验规模/集数替换的参数，具体配方与预算见 `CHECKPOINTS.md`。

### 1. 从零训练（方块，自动课程）

```bash
python scripts/rsl_rl/train.py --task Template-Ur5e-Drillgrasp-v0 --headless \
  --num_envs 2048 --max_iterations <迭代预算>
```

不加 `--final`，课程会自动推进；训练日志与 checkpoint 位于 `logs/rsl_rl/<experiment>/`。

### 2. 延迟鲁棒化微调

```bash
DELAY_OBS_MAX=1 DELAY_ACT_MAX=1 python scripts/rsl_rl/train.py \
  --task Template-Ur5e-Drillgrasp-v0 --headless --final \
  --resume --load_run <源 run> --checkpoint <权重> --max_iterations <迭代预算>
```

`--final` 切换到最终部署配置（关课程、门控终值、固定远起等），适合微调与验收。

### 3. 最终权重评测（单形状）

形状条件单权重使用 `SHAPE_OBS=1`（观测 112 维 = 111 维 + 形状位）。

```bash
# 方块（形状位 0）
SHAPE_OBS=1 python scripts/rsl_rl/eval_final.py \
  --checkpoint logs/rsl_rl/ur5e_grasp_v5/best/grasp_v60_distilled_aug_pose.pt \
  --num_envs <集数>

# 球（形状位 1；支持随机位姿时设置 BALL_POSE_RANGE）
SHAPE_OBS=1 OBJECT_KIND=sphere OBJECT_SIZE=0.03 BALL_POSE_RANGE=0.04 \
python scripts/rsl_rl/eval_final.py \
  --checkpoint logs/rsl_rl/ur5e_grasp_v5/best/grasp_v60_distilled_aug_pose.pt \
  --num_envs <集数>
```

评测输出包含净提升成功率、严格抓取成功率、首达力与漂移等指标。

### 4. 部署裕度评测

```bash
# 方块
python scripts/rsl_rl/eval_deploy.py \
  --checkpoint logs/rsl_rl/ur5e_grasp_v5/best/grasp_v60_distilled_aug_pose.pt \
  --scenario all --shape cube --num_envs <集数>

# 球（单形状 sphere；可用 BALL_POSE_RANGE 控制随机位姿）
SHAPE_OBS=1 OBJECT_KIND=sphere OBJECT_SIZE=0.03 BALL_POSE_RANGE=0.04 \
python scripts/rsl_rl/eval_deploy.py \
  --checkpoint logs/rsl_rl/ur5e_grasp_v5/best/grasp_v60_distilled_aug_pose.pt \
  --scenario all --shape ball --num_envs <集数>
```

`eval_deploy` 覆盖基线、观测/动作延迟、动作低通、观测噪声、手臂速率限幅及其组合；
`--shape ball` 使用单形状球环境（不走对象池）。

### 5. 可视化

```bash
SHAPE_OBS=1 python scripts/rsl_rl/play.py --task Template-Ur5e-Drillgrasp-v0 --final \
  --num_envs <环境数> \
  --checkpoint logs/rsl_rl/ur5e_grasp_v5/best/grasp_v60_distilled_aug_pose.pt
```

球可用 `OBJECT_KIND=sphere OBJECT_SIZE=0.03 BALL_POSE_RANGE=<半幅>`；`play.py` 支持 `--filter-beta`
查看部署侧低通效果。

### 6. 专家蒸馏（可选）

```bash
# 采集专家轨迹（--augment 1 使用部署扰动场景）
python scripts/analysis/collect_distill_data.py --checkpoint <专家权重> --shape cube|ball \
  --out <输出.pt> --num_envs <环境数> --steps <步数> --augment 1

# 行为克隆（PPO 前保存 model_bc.pt）
python scripts/rsl_rl/train.py --task Template-Ur5e-Drillgrasp-v0 --headless \
  --final --bc_data <数据.pt> --bc_epochs <轮数> --max_iterations 0
```

蒸馏不需要 PPO。数据采集与评测使用同一套扰动顺序（观测延迟/噪声 → 策略 → 动作低通 → 限幅 → 动作延迟）。

## 训练与评测方法

### 自动课程

课程由代码驱动：随成功率 EMA 自动推进远起距离、预备位、接触门阈值、四指贴近门与奖励退火。
`--final` 用于关闭课程、切到课程末态（部署配置）。

### 延迟鲁棒化与部署裕度

训练时可按集随机注入观测/动作延迟；部署裕度矩阵进一步评测观测/动作延迟、动作低通、噪声、
手臂速率限幅及组合场景。最终权重要求在这些不完美条件下仍能维持抓取与保持。

### 物体形状抽象

`mdp/object_geometry.py` 统一 box/sphere 的表面距离、表面向量、对置轴与场景 spawn；方块路径逐位不变。
单进程单形状用于分别训练/评测；多形状由一个额外的形状位区分。

### 专用权重与形状条件单权重

- 方块专用：从零 + 自动课程 + 延迟随机化；
- 球专用：从方块权重续训，再做延迟鲁棒化与随机位姿微调；
- 形状条件单权重：对两个专家的确定性轨迹做行为克隆，观测末尾拼接形状位（cube=0 / ball=1）；
  采集数据时使用与部署相同的扰动顺序，使学生在延迟/滤波下仍能复现专家行为。该学生为单一网络，
  不需要 PPO 微调；部署时由感知（或任务）提供形状位。

### 严格抓取口径

除“净提升”外，项目使用严格口径判断是否“真抓住”：达到成功高度后的一段时间内，指尖接触力需
持续达标，且水平漂移不超过限制。仅“推/滚/托举”到高度不算稳定抓取。

## 形状处理与对象池

- **Phase 1（形状抽象）**：`object_geometry` 支持 box / sphere，用于分别训练/评测；
- **Phase 2（对象池）**：曾实现“一个环境两物体、逐集随机激活”的混合环境，用于尝试无形状位的
  单一策略；发现池-球环境的重置分布与单形状环境不一致，球专家在池中会退化为推/滚；
- **当前最终方法不使用对象池**：一个权重在**单形状环境**中训练/评测，形状由显式的形状位给出；
  真机一次只有一个物体，单形状部署与实机一致。对象池代码与开关保留，供未来的混合/从零训练
  （方案 2）使用；在此之前需要先对齐池-球的重置分布。

## 当前交付与已知限制

**当前交付**

- 形状条件单权重：`logs/rsl_rl/ur5e_grasp_v5/best/grasp_v60_distilled_aug_pose.pt`，支持方块与球
  （球支持一定范围的随机位姿），严格口径与部署裕度达到与专用专家同档的水平；
- 专用专家：`grasp_v58_delayrobust.pt`（方块）、`grasp_ball_pose_delayrobust.pt`（球）；
- 名义位/清洁版单权重保留作对照。

**已知限制**

- 单权重依赖形状位：真机需要球/方块分类（或任务告知），当前未包含感知实现；
- 球在极端观测延迟下与专家仍有残余差距（安全延迟范围内表现稳定）；
- 手臂速率限幅低于任务合同要求时双方均不达标；
- 方块随机位姿未单独训练（依赖零样本容差）；球随机位姿已训练，范围以配置为准；
- 对象池的球重置、从零混合训练（方案 2）、柱体（Phase 3）与真机桥/感知/部署流程尚未完成；
- 全部结果来自仿真；真机还需 j4–j3 耦合对齐、相机标定与触觉标定。

## 文档

| 文档 | 内容 |
|---|---|
| `CHECKPOINTS.md` | 项目状态单一入口：版本演进、实验结论、复现配方与交付索引 |
| `DEPLOY_INTERFACE.md` | 真机接口合同：观测/动作/频率、起始位姿、校准与裕度 |
| `docs/CODE_GUIDE.md` | 代码详解：配置、MDP 模块、训练/评测脚本与修改指南 |
| `docs/PAPER_DRAFT.md` | 论文草稿（自动课程、延迟鲁棒化、部署裕度、形状扩展） |
| `docs/figures/` | 论文图表与逐图数据来源 |

## 致谢与许可

本项目基于 [Isaac Lab](https://isaac-sim.github.io/IsaacLab/) 与 [rsl_rl](https://github.com/leggedrobotics/rsl_rl)
构建。上游 Isaac Lab 采用 BSD-3-Clause 许可；第三方依赖遵循各自许可。
