# 图表数据来源（2026-12-11）

| 图 | 数据来源 |
|---|---|
| fig1 延迟-成功率 | logs/eval_deploy_full2.log（v57 表）、logs/eval_deploy_actdelay.log（v58 表）；100 集/档，确定性 |
| fig2 裕度热力图 | 同上两张表（13 个共有场景） |
| fig3 滤波扫描 | 同上（β=1.0/0.7/0.5/0.33；手颤=保持期手部关节速度 RMS） |
| fig4 位姿容差 | 位姿 sweep（±2/3/4cm，100 集/档）+ v57 验收表（0cm）；v57 权重 |
| fig5 v57 训练曲线 | TB 拼接：2026-10-11_11-44-05 → 10-12_03-31-38 → 10-12_08-58-48 → 10-12_21-27-34 |
| fig6 延迟微调对照 | TB：2026-10-15_02-01-11（v58）、2026-10-15_01-51-24（失败尝试） |
| fig7 动作空间迭代 | CHECKPOINTS ⑨⑩⑪（v49/v52/v53 验收表；训练预算不同，不可作严格同预算对比） |
| fig8 四指贴面 | 2026-10-13 验收探测记录（四尖盒距） |
| fig9 课程链 | env_cfg.CurriculumCfg 的 after_term 关系 |
| fig10 课程消融对比 | 无课程=logs/train_ablate_nocurr.log(文本解析,全 21790);自动课程=TB 拼接 runs57;100 迭代平滑;虚线=不稳定事件(约 13k/19.3k/20.1k/21.77k) |
| fig11 延迟时序 | 机制示意（无数据；对应 §4.2 语义） |
| fig12 球体扩展 | logs/ball_evals.log + logs/ball_delay_evals.log（200 集/项） |
| fig13 学生 vs 专家 | 严格: logs/pose_bc_{cube,ball}_200.log、logs/strict_v58_cube.log、logs/ball_pose_final.log（200 集）；部署: logs/deploy_pose_{cube,ball}.log、logs/eval_deploy_actdelay.log、logs/deploy_pose_ballexpert.log（100 集/场景） |
