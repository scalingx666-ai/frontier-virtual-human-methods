# Frontier Virtual Human Methods（FVHM）

**前沿 agent harness 能不能改进虚拟人体方法？**

面向全身生理的方法改进 benchmark：每个 task 给 agent 一个 **baseline 场景预测 / 干预方法** + 开源全身生理引擎（BioGears / Pulse），golden 来自钉死版本的引擎参考运行。agent 可以改进预测器、策略、一致性校准——任何方法层面的改动。reward 按「baseline 方法得分 → 引擎复现性上限 / oracle」归一化。

> 状态：**v0.1 设计稿**（详见 `docs/SPEC.md`，SPEC v0.2）。task 目录、baseline 代码与场景 golden 正在构建。

## 范围声明

本 benchmark 测的是「agent 能否改进基于开源生理引擎的全身场景预测 / 干预方法」；**不声称**临床有效性；临床标签赛道 license-gated、不随包。

## 四条赛道（4 个 task）

| task | 目标 | baseline（0 点） | golden | 主指标 |
|---|---|---|---|---|
| `S1-scenario-rollout` | 干预后生命体征轨迹预测 | persistence（保持基线常数） | BioGears 参考运行 | 1 − NRMSE 或 Pearson |
| `A1-intervention-policy` | 选干预最大化目标 | 不干预 | 网格搜索 oracle | 归一化回报 |
| `C1-multi-organ-consistency` | 带噪声多器官输出 → 一致状态 | 原样输出，不修正 | 引擎参考状态 | 1 − NRMSE / 约束满足率 |
| `L1-clinical-event` | 临床事件预测（脓毒症 / 死亡 / 再入院） | SOFA 类评分 | MIMIC-IV / eICU 标签 | AUROC（**license-gated，不随包**） |

首版做 S1 / A1 / C1；L1 放 roadmap。

## 评分

```
reward_s = clip((m_s − m_baseline_s) / (m_upper_s − m_baseline_s), 0, 1)
task reward = Σ weight_s · reward_s / Σ weight_s
```

- `m_baseline_s`：baseline 方法在该设定上的得分（persistence / 不干预 / 原始输出）
- `m_upper_s`：引擎两次独立运行（种子 / 步长 / 容差）的一致性，或 oracle 策略回报
- `upper − baseline < 0.05` 的设定在 build 时剔除
- **verifier 阶段不暴露引擎**（`infer.py` 离线）

## 提交物

- `/app/submission/method/` —— 改进后的方法代码，入口 `infer.py`
- `python infer.py --input <input.json> --output <prediction.json>`（离线）
- 实验代码 + `report.md`

## 计划中的仓库结构

```
frontier-virtual-human-methods/
├── README.md / README.zh-CN.md
├── LICENSE
├── docs/SPEC.md
└── tasks/<task-id>/{instruction.md, task.toml, environment/Dockerfile, tests/...}
```

## 与 FVCB 的关系

沿用 [`frontier-virtual-cell-posttraining`](https://github.com/scalingx666-ai/frontier-virtual-cell-posttraining)（FVCB）的 Harbor 任务格式、确定性 verifier 与归一化；问题从「后训练 CellGemma」换成「改进给定的 baseline 人体生理方法」。完整设计见 `docs/SPEC.md`。

## 许可

MIT（代码与文档）。
