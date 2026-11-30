# Copyright (c) 2022-2026, The Isaac Lab Project Developers.
# SPDX-License-Identifier: BSD-3-Clause

"""部署扰动垫片与评测场景（eval_deploy 与蒸馏数据采集共用）。

统一扰动顺序：观测延迟/噪声 → 策略 → 动作低通 → 手臂限幅 → 动作延迟。
- ``SCENARIOS``：eval_deploy 的 17 个部署裕度场景；
- ``AUG_SCENARIOS``：collect_distill_data 的 15 个增广场景；
- ``DeployShim``：原 eval_deploy 的垫片，增加 ``debug_raw_action``/``debug_obs_use``
  供行为克隆采集“策略原始动作”和“策略实际看到的扰动观测”。
"""

from __future__ import annotations

import collections

import torch

N_POS, N_VEL = 26, 26  # obs 前 52 维 = 关节位置 26 + 关节速度 26（见 DEPLOY_INTERFACE §2）

SCENARIOS = {
    "baseline": {},
    "filter_b0.7": {"beta": 0.7},
    "filter_b0.5": {"beta": 0.5},
    "filter_b0.33": {"beta": 0.33},
    "delay_d1": {"delay": 1},
    "delay_d2": {"delay": 2},
    "delay_d4": {"delay": 4},
    "noise": {"noise_pos": 0.002, "noise_vel": 0.01},
    "rate_arm0.5": {"rate_arm": 0.5},
    "rate_arm1.5": {"rate_arm": 1.5},
    "rate_arm2.0": {"rate_arm": 2.0},
    "filter_b0.5_d1": {"beta": 0.5, "delay": 1},
    "combo_b0.5_d2_noise": {"beta": 0.5, "delay": 2, "noise_pos": 0.002, "noise_vel": 0.01},
    "act_d1": {"act_delay": 1},
    "act_d2": {"act_delay": 2},
    "act_d1_b0.5": {"act_delay": 1, "beta": 0.5},
    "act_d1_obs_d1": {"act_delay": 1, "delay": 1},
}

AUG_SCENARIOS = {
    "clean": {},
    "delay1": {"delay": 1},
    "delay2": {"delay": 2},
    "delay4": {"delay": 4},
    "beta0.5": {"beta": 0.5},
    "beta0.33": {"beta": 0.33},
    "beta0.5_d1": {"beta": 0.5, "delay": 1},
    "beta0.5_d2_noise": {"beta": 0.5, "delay": 2, "noise_pos": 0.002, "noise_vel": 0.01},
    "beta0.5_d1_noise": {"beta": 0.5, "delay": 1, "noise_pos": 0.002, "noise_vel": 0.01},
    "act1": {"act_delay": 1},
    "act2": {"act_delay": 2},
    "act1_b0.5": {"act_delay": 1, "beta": 0.5},
    "act1_obs1": {"act_delay": 1, "delay": 1},
    "rate1.5": {"rate_arm": 1.5},
    "rate2.0": {"rate_arm": 2.0},
}


class DeployShim:
    """策略垫片：观测延迟/噪声 → 策略 → 动作低通 → 手臂限幅 → 动作延迟。

    与真机链路顺序一致；``debug_raw_action`` 为滤波/限幅/延迟之前的策略输出
    （蒸馏数据采集的目标动作），``debug_obs_use`` 为策略实际看到的扰动观测。
    """

    def __init__(
        self,
        policy,
        beta=None,
        delay=0,
        rate_arm=None,
        noise_pos=0.0,
        noise_vel=0.0,
        act_delay=0,
    ):
        self.policy = policy
        self.beta = beta
        self.delay = int(delay)
        self.rate_arm = rate_arm
        self.act_delay = int(act_delay)
        self.noise_pos = float(noise_pos)
        self.noise_vel = float(noise_vel)
        self._act_buf = []
        self._hist = None
        self._prev = None
        self.debug_raw_action = None
        self.debug_obs_use = None

    def reset(self):
        """episode 开始时清空延迟缓冲与滤波状态（模拟真机重启后无历史）。"""
        self._hist = collections.deque(maxlen=self.delay + 1) if self.delay > 0 else None
        self._act_buf = []
        self._prev = None

    def __call__(self, obs):
        # obs 是 TensorDict（键 'policy'/'critic'）：垫片只操作 policy 张量
        t = obs["policy"]

        # 1) 观测延迟：延迟未满时用最旧样本（真机等同“刚上电还没新帧”）
        if self._hist is not None:
            self._hist.append(t.detach().clone())
            obs_use = self._hist[0]
        else:
            obs_use = t

        # 2) 观测噪声：只加在前 52 维（关节位置差/速度）
        if self.noise_pos > 0.0 or self.noise_vel > 0.0:
            obs_use = obs_use.clone()
            if self.noise_pos > 0.0:
                obs_use[:, 0:N_POS] += torch.randn_like(obs_use[:, 0:N_POS]) * self.noise_pos
            if self.noise_vel > 0.0:
                obs_use[:, N_POS : N_POS + N_VEL] += (
                    torch.randn_like(obs_use[:, N_POS : N_POS + N_VEL]) * self.noise_vel
                )
        self.debug_obs_use = obs_use.detach().clone()

        if self._hist is not None or self.noise_pos > 0.0 or self.noise_vel > 0.0:
            obs_td = obs.clone()
            obs_td["policy"] = obs_use
            a = self.policy(obs_td)
        else:
            a = self.policy(obs)
        self.debug_raw_action = a.detach().clone()

        if self._prev is None:
            self._prev = a.detach().clone()

        # 3) 动作低通：EMA（用上一发出值，含已被限幅的结果 → 与真机伺服一致）
        if self.beta is not None and self.beta < 1.0:
            a = self.beta * a + (1.0 - self.beta) * self._prev

        # 4) 手臂步间限幅（raw 空间；手部已有环境内 max_delta 保护）
        if self.rate_arm is not None:
            a = a.clone()
            d = (a[:, :6] - self._prev[:, :6]).clamp(-self.rate_arm, self.rate_arm)
            a[:, :6] = self._prev[:, :6] + d

        # 5) 动作延迟：命令晚 act_delay 步才生效（滤波→限幅→传输/执行器滞后）
        if self.act_delay > 0:
            self._act_buf.append(a.detach().clone())
            if len(self._act_buf) <= self.act_delay:
                a = torch.zeros_like(a)
            else:
                a = self._act_buf.pop(0)

        self._prev = a.detach().clone()
        return a
