# UR5e + 16 自由度灵巧手抓取（Isaac Lab）

> 基于 NVIDIA Isaac Lab / Isaac Sim 的桌面抓取项目：UR5e 机械臂 + 16 自由度灵巧手，
> 学习“接近 → 抓取 → 提起”的完整策略，并面向真机部署做延迟/滤波鲁棒化、部署裕度评测与
> 基元物体（方块/球）的形状泛化。

## 项目状态（结题）

- **最终交付**：形状条件单权重 `logs/rsl_rl/ur5e_grasp_v5/best/grasp_v60_distilled_aug_pose.pt`
  （观测 112 维 = 111 + 形状位），一个权重支持方块与球（球支持一定范围的随机位姿）。
- **最终方法**：专家蒸馏（行为克隆）+ 部署扰动增广；不做 PPO 微调。
- **已取消**：从零/混合训练（方案 2）；对象池代码已移除。从零训练代码与历史实验保留，
  作为方法记录与对照。
- **状态入口**：`CHECKPOINTS.md` 汇总当前交付、复现配方与全部历史结论。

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
- **严格抓取口径**：除“提到高度”外，还检查保持期的指尖接触力与水平漂移，排除推/滚/托举。
- **完整文档**：接口合同、实验记录、代码详解与论文草稿。

## 任务与环境

| 项 | 说明 |
|---|---|
| 机器人 | UR5e 机械臂 + 16 自由度灵巧手 |
| 物体 | 方块与球（同尺寸基元，尺寸可配置） |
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
│       ├── ur5e_drillgrasp.py           # 环境类（ManagerBasedRLEnv 薄封装）
│       ├── mdp/                         # actions/observations/rewards/curriculum/events/
│       │                                # termination/object_geometry/delay
│       └── agents/                      # PPO 配置与 σ 护栏
├── scripts/rsl_rl/                      # train / play / eval_final / eval_deploy / cli_args
├── scripts/analysis/                    # collect_distill_data / make_paper_figures
├── scripts/                             # list_envs / zero_agent / random_agent
├── docs/                                # 论文草稿、代码详解、图表与数据来源
├── CHECKPOINTS.md                       # 状态单一入口：版本/实验/结论/复现
├── DEPLOY_INTERFACE.md                  # 真机接口合同（观测/动作/频率/校准）
└── logs/                                # 训练与评测产物（gitignore；best/ 权重已入库）
```

## 安装与依赖

1. 按 Isaac Lab 官方指南安装 Isaac Sim / Isaac Lab，并使用其 Python 环境。开发环境为
   Isaac Sim 5.1 + Isaac Lab（Python 3.11）。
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

5. 训练/评测需要支持 Isaac Sim 的 NVIDIA GPU。`train.py` / `eval_final.py` / `eval_deploy.py`
   默认 headless；`play.py` 需要图形界面（可用 `--video` 录制）。
6. 代码格式化（可选）：仓库包含 pre-commit 配置，安装 `pre-commit` 后运行
   `pre-commit run --all-files`。

## 快速开始

以下命令均以仓库根目录为工作目录，使用安装了 Isaac Lab 的 Python 解释器；尖括号 `<...>` 为需要按
实验规模/集数替换的参数。具体复现配方与预算见 `CHECKPOINTS.md`。

### 0. 环境变量速查

| 变量 | 作用 | 取值 / 默认 |
|---|---|---|
| `OBJECT_KIND` | 物体形状 | `box`（默认）/ `sphere` |
| `OBJECT_SIZE` | box 半边长 / sphere 半径（m） | `0.03` |
| `SHAPE_OBS` | 在观测末位追加形状位（111 → 112） | `1` 开启；最终单权重必须开启 |
| `CUBE_POSE_RANGE` | 方块 x/y 随机化半幅（m） | `0` 关闭 |
| `BALL_POSE_RANGE` | 球 x/y 随机化半幅（m） | `0` 关闭；球随机位姿训练/评测用 `0.04` |
| `DELAY_OBS_MAX` | 训练时每集随机观测延迟上限（步） | `0` 关闭 |
| `DELAY_ACT_MAX` | 训练时每集随机动作延迟上限（步） | `0` 关闭 |

### 1. 从零训练（方块，自动课程）

```bash
python scripts/rsl_rl/train.py --task Template-Ur5e-Drillgrasp-v0 --headless \
  --num_envs 2048 --max_iterations <迭代预算>
```

不加 `--final`，课程会自动推进；训练日志与 checkpoint 位于 `logs/rsl_rl/<experiment>/`。
从零训练仍可用于研究与对照，但它不是最终交付方法（见“项目状态”）。

### 2. 延迟鲁棒化微调（专家）

```bash
DELAY_OBS_MAX=1 DELAY_ACT_MAX=1 python scripts/rsl_rl/train.py \
  --task Template-Ur5e-Drillgrasp-v0 --headless --final \
  --resume --load_run <源 run> --checkpoint <model.pt> --max_iterations <迭代预算>
```

`--final` 切换到最终部署配置（关课程、门控终值、固定远起等），适合微调与验收。

### 3. 最终单权重评测（严格口径）

形状条件单权重使用 `SHAPE_OBS=1`（观测 112 维 = 111 维 + 形状位）。

```bash
# 方块（形状位 0）
SHAPE_OBS=1 python scripts/rsl_rl/eval_final.py \
  --checkpoint logs/rsl_rl/ur5e_grasp_v5/best/grasp_v60_distilled_aug_pose.pt \
  --num_envs <集数> --steps 300

# 球（形状位 1；BALL_POSE_RANGE 控制随机位姿）
SHAPE_OBS=1 OBJECT_KIND=sphere OBJECT_SIZE=0.03 BALL_POSE_RANGE=0.04 \
python scripts/rsl_rl/eval_final.py \
  --checkpoint logs/rsl_rl/ur5e_grasp_v5/best/grasp_v60_distilled_aug_pose.pt \
  --num_envs <集数> --steps 300
```

评测输出包含净提升成功率、严格抓取成功率、首达力与漂移等指标。

### 4. 部署裕度评测（17 场景）

```bash
# 方块
SHAPE_OBS=1 python scripts/rsl_rl/eval_deploy.py \
  --checkpoint logs/rsl_rl/ur5e_grasp_v5/best/grasp_v60_distilled_aug_pose.pt \
  --scenario all --shape cube --num_envs <集数>

# 球（单形状 sphere；BALL_POSE_RANGE 控制随机位姿）
SHAPE_OBS=1 BALL_POSE_RANGE=0.04 python scripts/rsl_rl/eval_deploy.py \
  --checkpoint logs/rsl_rl/ur5e_grasp_v5/best/grasp_v60_distilled_aug_pose.pt \
  --scenario all --shape ball --num_envs <集数>
```

`eval_deploy` 覆盖基线、观测/动作延迟、动作低通、观测噪声、手臂速率限幅及其组合；`--shape cube`
或 `--shape ball` 使用对应的单形状环境，`--shape auto` 沿用环境变量。单项注入示例：

```bash
SHAPE_OBS=1 python scripts/rsl_rl/eval_deploy.py --scenario custom \
  --checkpoint <权重> --shape cube --num_envs <集数> \
  --beta 0.5 --delay 2 --act-delay 1 --rate-arm 1.5 --noise-pos 0.002 --noise-vel 0.01
```

### 5. 可视化

```bash
SHAPE_OBS=1 python scripts/rsl_rl/play.py --task Template-Ur5e-Drillgrasp-v0 --final \
  --num_envs <环境数> \
  --checkpoint logs/rsl_rl/ur5e_grasp_v5/best/grasp_v60_distilled_aug_pose.pt
```

球可用 `OBJECT_KIND=sphere OBJECT_SIZE=0.03 BALL_POSE_RANGE=<半幅>`；`play.py` 支持
`--filter-beta` 查看部署侧低通效果。

### 6. 专家蒸馏复现（最终单权重）

```bash
# 1) 采集专家数据（--augment 1 = 使用 15 个部署场景：clean + 14 种扰动组合）
python scripts/analysis/collect_distill_data.py \
  --checkpoint logs/rsl_rl/ur5e_grasp_v5/best/grasp_v58_delayrobust.pt --shape cube \
  --out logs/distill/cube_aug.pt --num_envs 200 --steps 300 --augment 1

BALL_POSE_RANGE=0.04 python scripts/analysis/collect_distill_data.py \
  --checkpoint logs/rsl_rl/ur5e_grasp_v5/best/grasp_ball_pose_delayrobust.pt --shape ball \
  --out logs/distill/ball_aug_pose.pt --num_envs 200 --steps 300 --augment 1

# 2) 按 50/50 合并数据（形状位已由采集脚本拼接到观测末位）
python - <<'PY'
import torch
a = torch.load('logs/distill/cube_aug.pt', weights_only=False)
b = torch.load('logs/distill/ball_aug_pose.pt', weights_only=False)
torch.save({'obs': torch.cat([a['obs'], b['obs']]), 'act': torch.cat([a['act'], b['act']])},
           'logs/distill/bc_data_aug_pose.pt')
PY

# 3) 行为克隆（仅 BC，不跑 PPO；--max_iterations 0）
SHAPE_OBS=1 python scripts/rsl_rl/train.py --task Template-Ur5e-Drillgrasp-v0 --headless \
  --final --num_envs 2048 --bc_data logs/distill/bc_data_aug_pose.pt \
  --bc_epochs 100 --max_iterations 0
```

采集输出为 `(obs, act) = (112, 22)`：专家在 111 维单形状环境中运行，形状位由脚本追加；动作为
专家滤波前的原始动作。数据采集与 `eval_deploy` 使用同一套扰动顺序（观测延迟/噪声 → 策略 →
动作低通 → 限幅 → 动作延迟）。蒸馏不需要 PPO 微调。

## 训练与评测方法

### 自动课程

课程由代码驱动：随成功率 EMA 自动推进远起距离、预备位、接触门阈值、四指贴近门与奖励退火。
`--final` 用于关闭课程、切到课程末态（部署配置）。

### 延迟鲁棒化与部署裕度

训练时可按集随机注入观测/动作延迟；部署裕度矩阵进一步评测观测/动作延迟、动作低通、噪声、
手臂速率限幅及组合场景。最终权重要求在这些不完美条件下仍能维持抓取与保持。

### 物体形状抽象

`mdp/object_geometry.py` 统一 box/sphere 的表面距离、表面向量、对置轴与场景 spawn；
方块路径逐位不变。单进程单形状用于分别训练/评测；多形状由额外的形状位区分。

### 专家蒸馏与形状条件单权重

- 方块专家：从零 + 自动课程 + 延迟随机化；
- 球专家：从方块权重续训，再做延迟鲁棒化与随机位姿微调；
- 形状条件单权重：对两个专家的轨迹做行为克隆，观测末尾拼接形状位（cube=0 / ball=1）；
  采集数据时使用与部署相同的扰动顺序，使学生在延迟/滤波下仍能复现专家行为。该学生为单一网络，
  不需要 PPO 微调；部署时由感知（或任务）提供形状位。

### 严格抓取口径

除“净提升”外，项目使用严格口径判断是否“真抓住”：达到成功高度后的一段时间内，指尖接触力需
持续达标，且水平漂移不超过限制。仅“推/滚/托举”到高度不算稳定抓取。

### 项目范围说明

- **从零/混合训练**：从零训练代码仍在，但“从零 + 对象池混合”的方案 2 已取消，不作为最终交付；
- **对象池**：曾用于“一个环境两物体、逐集随机激活”的实验；因严格口径下球退化，相关代码与开关
  已在结题时移除；
- **最终方法**：单形状环境 + 形状位 + 专家蒸馏，与真机“一次只有一个物体”的部署方式一致；
- **柱体与真机**：柱体（Phase 3）、真机桥/感知/部署流程尚未完成。

## 当前交付

| 角色 | 权重 | 输入 | 说明 |
|---|---|---|---|
| **最终单权重** | `grasp_v60_distilled_aug_pose.pt` | 112 | 方块 + 球（球带随机位姿）；严格口径与专家同档 |
| 方块专家 | `grasp_v58_delayrobust.pt` | 111 | 从零 + 自动课程 + 延迟鲁棒化 |
| 球专家 | `grasp_ball_pose_delayrobust.pt` | 111 | 延迟鲁棒 + 随机位姿微调 |
| 名义位/清洁对照 | `grasp_v60_distilled.pt` / `grasp_v60_distilled_aug.pt` | 112 | 蒸馏中间版本 |
| 无延迟基线/回退 | `grasp_v57_scratch_autofinal.pt` | 111 | 从零全自动；无延迟鲁棒化 |

权重位于 `logs/rsl_rl/ur5e_grasp_v5/best/`（已入库）。失败/暂停 run 与旧数据已按需清理；
历史权重保留作对照。

## 已知限制

- 单权重依赖形状位：真机需要球/方块分类（或任务告知），当前未包含感知实现；
- 形状扩展目前仅两种基元（box/sphere）、固定尺寸、单形状环境；混合形状 batch、形状位消融与
  held-out 尺寸/形状尚未评估（见 `docs/OBJECT_EXTENSION_REVIEW.md`）；
- 球在极端观测延迟下与专家仍有残余差距（安全延迟范围内表现稳定）；
- 手臂速率限幅低于任务合同要求时双方均不达标；
- 方块随机位姿未单独训练（依赖零样本容差）；球随机位姿已训练，范围以配置为准；
- 柱体（Phase 3）与真机桥/感知/部署流程尚未完成；
- 全部结果来自仿真；真机还需 j4–j3 耦合对齐、相机标定与触觉标定。

## 常见问题

- **观测维度不匹配（111 vs 112）**：最终单权重是 112 维，必须设 `SHAPE_OBS=1`；单形状专家
  （v57/v58/球专家）是 111 维，不要设 `SHAPE_OBS=1`。
- **`eval_deploy` 用最终权重时也要 `SHAPE_OBS=1`**：`--shape cube/ball` 只切换物体几何，
  不会自动改变观测维度。
- **球评测为什么用单形状环境**：对象池的球重置分布与单形状不一致，会把球测成推/滚；对象池已移除，
  最终球评测统一用 `OBJECT_KIND=sphere` 的单形状环境。
- **资产路径报错**：环境配置中的 USD 路径是本机绝对路径，换机器时需改成自己的资产位置。
- **显存不足**：减小 `--num_envs`（训练默认 2048，评测常用 100/200）。
- **想复现 v59/对象池历史**：对象池实现见 `4980ba4` 之前的 git 历史（如提交 `876990b`）；
  当前分支不再提供 `OBJECT_POOL` / `EVAL_SHAPE` 等开关。
- **`eval_deploy --shape ball` 力为 0**：旧版本曾误用池-球环境；当前单形状路径已修复，确保使用
  `--shape ball` 且最终权重带 `SHAPE_OBS=1`。

## 文档

| 文档 | 内容 |
|---|---|
| `CHECKPOINTS.md` | 项目状态单一入口：版本演进、实验结论、复现配方与交付索引 |
| `DEPLOY_INTERFACE.md` | 真机接口合同：观测/动作/频率、起始位姿、校准与裕度 |
| `docs/CODE_GUIDE.md` | 代码详解：配置、MDP 模块、训练/评测脚本与修改指南 |
| `docs/OBJECT_EXTENSION_REVIEW.md` | 物体扩展方式评审：文献/开源对照、合理性、规范缺口与补实验优先级 |
| `docs/PAPER_DRAFT.md` | 论文草稿（自动课程、延迟鲁棒化、部署裕度、形状扩展、蒸馏） |
| `docs/figures/` | 论文图表与逐图数据来源 |

## 致谢与许可

本项目基于 [Isaac Lab](https://isaac-sim.github.io/IsaacLab/) 与 [rsl_rl](https://github.com/leggedrobotics/rsl_rl)
构建。上游 Isaac Lab 采用 BSD-3-Clause 许可；第三方依赖遵循各自许可。
