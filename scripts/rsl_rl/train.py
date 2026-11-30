# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Script to train RL agent with RSL-RL."""

"""Launch Isaac Sim Simulator first."""

import argparse
import sys

from isaaclab.app import AppLauncher

# local imports
import cli_args  # isort: skip

# add argparse arguments
parser = argparse.ArgumentParser(description="Train an RL agent with RSL-RL.")
parser.add_argument("--video", action="store_true", default=False, help="Record videos during training.")
parser.add_argument("--video_length", type=int, default=200, help="Length of the recorded video (in steps).")
parser.add_argument("--video_interval", type=int, default=2000, help="Interval between video recordings (in steps).")
parser.add_argument("--num_envs", type=int, default=None, help="Number of environments to simulate.")
parser.add_argument("--task", type=str, default=None, help="Name of the task.")
parser.add_argument(
    "--agent", type=str, default="rsl_rl_cfg_entry_point", help="Name of the RL agent configuration entry point."
)
parser.add_argument("--seed", type=int, default=None, help="Seed used for the environment")
parser.add_argument("--max_iterations", type=int, default=None, help="RL Policy training iterations.")
parser.add_argument(
    "--distributed", action="store_true", default=False, help="Run training with multiple GPUs or nodes."
)
parser.add_argument("--export_io_descriptors", action="store_true", default=False, help="Export IO descriptors.")
parser.add_argument(
    "--ray-proc-id", "-rid", type=int, default=None, help="Automatically configured by Ray integration, otherwise None."
)
# append RSL-RL cli arguments
cli_args.add_rsl_rl_args(parser)
# append AppLauncher cli args
AppLauncher.add_app_launcher_args(parser)
parser.add_argument(
    "--final",
    action="store_true",
    default=False,
    help="[交付] 在自动课程末态=最终部署配置下训练/微调（关课程、门控终值、t2 自由、contact_gate 保持 k=1、thr→0.15）。",
)
# [v60 蒸馏] 形状条件学生的 BC 热启动（仅初次训练；--resume 时自动跳过）
parser.add_argument("--bc_data", type=str, default=None, help="BC 数据 .pt（obs 112 / act 22）")
parser.add_argument("--bc_epochs", type=int, default=0, help="BC 轮数（0=不启用）")
parser.add_argument("--bc_lr", type=float, default=1e-3, help="BC Adam 学习率")
parser.add_argument("--bc_batch", type=int, default=4096, help="BC batch 大小")
args_cli, hydra_args = parser.parse_known_args()

# always enable cameras to record video
if args_cli.video:
    args_cli.enable_cameras = True

# clear out sys.argv for Hydra
sys.argv = [sys.argv[0]] + hydra_args

# launch omniverse app
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

"""Check for minimum supported RSL-RL version."""

import importlib.metadata as metadata
import platform

from packaging import version

# check minimum supported rsl-rl version
RSL_RL_VERSION = "3.0.1"
installed_version = metadata.version("rsl-rl-lib")
if version.parse(installed_version) < version.parse(RSL_RL_VERSION):
    if platform.system() == "Windows":
        cmd = [r".\isaaclab.bat", "-p", "-m", "pip", "install", f"rsl-rl-lib=={RSL_RL_VERSION}"]
    else:
        cmd = ["./isaaclab.sh", "-p", "-m", "pip", "install", f"rsl-rl-lib=={RSL_RL_VERSION}"]
    print(
        f"Please install the correct version of RSL-RL.\nExisting version is: '{installed_version}'"
        f" and required version is: '{RSL_RL_VERSION}'.\nTo install the correct version, run:"
        f"\n\n\t{' '.join(cmd)}\n"
    )
    exit(1)

"""Rest everything follows."""

import logging
import os
import time
from datetime import datetime

import gymnasium as gym
import torch
from rsl_rl.runners import DistillationRunner, OnPolicyRunner

from isaaclab.envs import (
    DirectMARLEnv,
    DirectMARLEnvCfg,
    DirectRLEnvCfg,
    ManagerBasedRLEnvCfg,
    multi_agent_to_single_agent,
)
from isaaclab.utils.dict import print_dict
from isaaclab.utils.io import dump_yaml

from isaaclab_rl.rsl_rl import RslRlBaseRunnerCfg, RslRlVecEnvWrapper

try:
    from isaaclab_rl.rsl_rl import handle_deprecated_rsl_rl_cfg
    _HAS_DEPRECATED_HANDLER = True
except ImportError:
    _HAS_DEPRECATED_HANDLER = False

import isaaclab_tasks  # noqa: F401
from isaaclab_tasks.utils import get_checkpoint_path
from isaaclab_tasks.utils.hydra import hydra_task_config

# import logger
logger = logging.getLogger(__name__)

import ur5e_drillgrasp.tasks  # noqa: F401

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
torch.backends.cudnn.deterministic = False
torch.backends.cudnn.benchmark = False


@hydra_task_config(args_cli.task, args_cli.agent)
def main(env_cfg: ManagerBasedRLEnvCfg | DirectRLEnvCfg | DirectMARLEnvCfg, agent_cfg: RslRlBaseRunnerCfg):
    """Train with RSL-RL agent."""
    # override configurations with non-hydra CLI arguments
    agent_cfg = cli_args.update_rsl_rl_cfg(agent_cfg, args_cli)
    env_cfg.scene.num_envs = args_cli.num_envs if args_cli.num_envs is not None else env_cfg.scene.num_envs
    agent_cfg.max_iterations = (
        args_cli.max_iterations if args_cli.max_iterations is not None else agent_cfg.max_iterations
    )

    # handle deprecated configurations (版本兼容)
    if _HAS_DEPRECATED_HANDLER:
        agent_cfg = handle_deprecated_rsl_rl_cfg(agent_cfg, installed_version)

    # set the environment seed
    # note: certain randomizations occur in the environment initialization so we set the seed here
    if getattr(args_cli, "final", False):
        import importlib

        _m = importlib.import_module(
            "ur5e_drillgrasp.tasks.manager_based.ur5e_drillgrasp.ur5e_drillgrasp_env_cfg"
        )
        _m.apply_final_deploy_overrides(env_cfg)
        print("[INFO] --final: 已应用末态/最终部署配置（微调模式）")

    env_cfg.seed = agent_cfg.seed
    env_cfg.sim.device = args_cli.device if args_cli.device is not None else env_cfg.sim.device
    # check for invalid combination of CPU device with distributed training
    if args_cli.distributed and args_cli.device is not None and "cpu" in args_cli.device:
        raise ValueError(
            "Distributed training is not supported when using CPU device. "
            "Please use GPU device (e.g., --device cuda) for distributed training."
        )

    # multi-gpu training configuration
    if args_cli.distributed:
        env_cfg.sim.device = f"cuda:{app_launcher.local_rank}"
        agent_cfg.device = f"cuda:{app_launcher.local_rank}"

        # set seed to have diversity in different threads
        seed = agent_cfg.seed + app_launcher.local_rank
        env_cfg.seed = seed
        agent_cfg.seed = seed

    # specify directory for logging experiments
    # 锚定到项目根目录（scripts/rsl_rl/../../），避免从不同 CWD 启动时日志分散到各处
    _project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    log_root_path = os.path.join(_project_root, "logs", "rsl_rl", agent_cfg.experiment_name)
    log_root_path = os.path.abspath(log_root_path)
    print(f"[INFO] Logging experiment in directory: {log_root_path}")
    # specify directory for logging runs: {time-stamp}_{run_name}
    log_dir = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    # The Ray Tune workflow extracts experiment name using the logging line below, hence, do not
    # change it (see PR #2346, comment-2819298849)
    print(f"Exact experiment name requested from command line: {log_dir}")
    if agent_cfg.run_name:
        log_dir += f"_{agent_cfg.run_name}"
    log_dir = os.path.join(log_root_path, log_dir)

    # set the IO descriptors export flag if requested
    if isinstance(env_cfg, ManagerBasedRLEnvCfg):
        env_cfg.export_io_descriptors = args_cli.export_io_descriptors
    else:
        logger.warning(
            "IO descriptors are only supported for manager based RL environments. No IO descriptors will be exported."
        )

    # set the log directory for the environment (works for all environment types)
    env_cfg.log_dir = log_dir

    # create isaac environment
    env = gym.make(args_cli.task, cfg=env_cfg, render_mode="rgb_array" if args_cli.video else None)

    # convert to single-agent instance if required by the RL algorithm
    if isinstance(env.unwrapped, DirectMARLEnv):
        env = multi_agent_to_single_agent(env)

    # save resume path before creating a new log_dir
    if agent_cfg.resume or agent_cfg.algorithm.class_name == "Distillation":
        resume_path = get_checkpoint_path(log_root_path, agent_cfg.load_run, agent_cfg.load_checkpoint)

    # wrap for video recording
    if args_cli.video:
        video_kwargs = {
            "video_folder": os.path.join(log_dir, "videos", "train"),
            "step_trigger": lambda step: step % args_cli.video_interval == 0,
            "video_length": args_cli.video_length,
            "disable_logger": True,
        }
        print("[INFO] Recording videos during training.")
        print_dict(video_kwargs, nesting=4)
        env = gym.wrappers.RecordVideo(env, **video_kwargs)

    start_time = time.time()

    # wrap around environment for rsl-rl
    env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)

    # [2026-10-14 A·延迟鲁棒化] 观测/动作延迟随机化（环境变量开关，默认关 = 零影响）
    #   DELAY_OBS_MAX=2 DELAY_ACT_MAX=1：每集每环境独立采样，集内不变（文献惯例）
    _d_obs = int(os.environ.get("DELAY_OBS_MAX", "0"))
    _d_act = int(os.environ.get("DELAY_ACT_MAX", "0"))
    if _d_obs > 0 or _d_act > 0:
        from ur5e_drillgrasp.tasks.manager_based.ur5e_drillgrasp.mdp.delay import DelayVecEnvWrapper

        env = DelayVecEnvWrapper(env, obs_max=_d_obs, act_max=_d_act)
        print(f"[INFO] 延迟鲁棒化已开启: DELAY_OBS_MAX={_d_obs}, DELAY_ACT_MAX={_d_act}", flush=True)

    # create runner from rsl-rl
    if agent_cfg.class_name == "OnPolicyRunner":
        runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=log_dir, device=agent_cfg.device)
    elif agent_cfg.class_name == "DistillationRunner":
        runner = DistillationRunner(env, agent_cfg.to_dict(), log_dir=log_dir, device=agent_cfg.device)
    else:
        raise ValueError(f"Unsupported runner class: {agent_cfg.class_name}")
    # write git state to logs
    runner.add_git_repo_to_log(__file__)
    # load the checkpoint
    if agent_cfg.resume or agent_cfg.algorithm.class_name == "Distillation":
        print(f"[INFO]: Loading model checkpoint from: {resume_path}")
        # load previously trained model
        runner.load(resume_path)
        # [2026-09-21 v5.7 监控自主] rsl_rl 的 runner.load 连优化器状态一起恢复
        #   （optimizer.load_state_dict 含 param_groups 的 lr）→ 配置里的 learning_rate 会被
        #   checkpoint 里的旧 lr 覆盖。实证：lr 8e-5/2e-5 两次改动与旧 run 轨迹 bit-identical，
        #   实际一直跑在 1.5e-4。加载后强制用配置值覆盖（动量/二阶矩保留=热启动）。
        try:
            for _g in runner.alg.optimizer.param_groups:
                _g["lr"] = agent_cfg.algorithm.learning_rate
            print(f"[INFO]: 优化器 lr 已按配置覆盖为 {agent_cfg.algorithm.learning_rate}")
        except Exception as _exc:  # noqa: BLE001
            print(f"[WARN]: 覆盖优化器 lr 失败（不影响运行，但 lr 可能沿用旧值）: {_exc}")

    # [v60 蒸馏] BC 热启动：用方块/球专家的 (obs+形状位, act) 先监督训练 actor 均值
    if args_cli.bc_data and args_cli.bc_epochs > 0 and not agent_cfg.resume:
        import torch.nn.functional as F
        _data = torch.load(args_cli.bc_data, map_location="cpu")
        _obs = _data["obs"].float().to(agent_cfg.device)
        _act = _data["act"].float().to(agent_cfg.device)
        _actor = runner.alg.policy  # rsl_rl: PPO 的网络挂在 alg.policy（ActorCritic）
        try:
            _actor.actor_obs_normalizer.update(_obs)
        except Exception as _e:  # noqa: BLE001
            print(f"[WARN] actor normalizer update 失败: {_e}")
        _opt = torch.optim.Adam(_actor.actor.parameters(), lr=args_cli.bc_lr)
        _N, _bs = _obs.shape[0], int(args_cli.bc_batch)
        print(f"[BC] samples={_N} obs={tuple(_obs.shape)} act={tuple(_act.shape)} "
              f"epochs={args_cli.bc_epochs} bs={_bs} lr={args_cli.bc_lr}", flush=True)
        for _ep in range(args_cli.bc_epochs):
            _perm = torch.randperm(_N, device=agent_cfg.device)
            _tot = 0.0
            for _i in range(0, _N, _bs):
                _idx = _perm[_i:_i + _bs]
                _pred = _actor.actor(_actor.actor_obs_normalizer(_obs[_idx]))
                _loss = F.mse_loss(_pred, _act[_idx])
                _opt.zero_grad(set_to_none=True)
                _loss.backward()
                _opt.step()
                _tot += _loss.item() * _idx.numel()
            if _ep == 0 or (_ep + 1) % 10 == 0 or _ep == args_cli.bc_epochs - 1:
                print(f"[BC] epoch {_ep + 1}/{args_cli.bc_epochs} mse={_tot / _N:.6f}", flush=True)
        # BC 后把探索噪声降到专家同档（否则 PPO 首轮 std=1.0 会破坏 BC 行为）
        try:
            with torch.no_grad():
                if hasattr(_actor, "std") and _actor.std is not None:
                    _actor.std.data.fill_(0.1)
                elif hasattr(_actor, "log_std") and _actor.log_std is not None:
                    import math as _math
                    _actor.log_std.data.fill_(_math.log(0.1))
            print("[BC] 探索噪声 std 初始化为 0.1", flush=True)
        except Exception as _e:  # noqa: BLE001
            print(f"[WARN] std 初始化失败: {_e}")
        # 保存 BC 后、PPO 前的策略（诊断/可直接使用；PPO 的全新 critic 首轮更新可能破坏它）
        try:
            os.makedirs(log_dir, exist_ok=True)
            runner._prepare_logging_writer()  # 初始化 logger_type（save 内部会读它）
            runner.save(os.path.join(log_dir, "model_bc.pt"), 0)
            print("[BC] 已保存 model_bc.pt（PPO 前）", flush=True)
        except Exception as _e:  # noqa: BLE001
            print(f"[WARN] model_bc.pt 保存失败: {_e}")
        del _data, _obs, _act, _perm, _opt
        torch.cuda.empty_cache()

    # dump the configuration into log-directory
    dump_yaml(os.path.join(log_dir, "params", "env.yaml"), env_cfg)
    dump_yaml(os.path.join(log_dir, "params", "agent.yaml"), agent_cfg)

    # run training
    runner.learn(num_learning_iterations=agent_cfg.max_iterations, init_at_random_ep_len=True)

    print(f"Training time: {round(time.time() - start_time, 2)} seconds")

    # close the simulator
    env.close()


if __name__ == "__main__":
    # run the main function
    main()
    # close sim app
    simulation_app.close()
