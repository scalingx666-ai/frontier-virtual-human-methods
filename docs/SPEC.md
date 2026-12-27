# FVHM —— Frontier Virtual Human Method-improvement（SPEC v0.2）

模板：FVCB（`frontier-virtual-cell-posttraining`） · 2026-12-27
一句话：**给 baseline 全身场景预测 / 干预决策方法 + 开源全身生理引擎，问 agent「能不能改进它」；verifier 在留出场景上比对引擎参考运行，按「baseline 得分 → 引擎复现性上限 / oracle」归一化。**

## 0. 定位与范围声明

- 虚拟人体 = 全身多系统耦合（心血管 / 呼吸 / 代谢 / 神经 ...）。可用的是开源全身生理引擎 **BioGears** / **Pulse**（均 Apache-2.0，实时）。
- 任务语义：问 agent 能不能改进一个给定的 baseline 方法（预测模型、干预策略、一致性校准……）；不限方法，不需要后训练某个大模型。
- 范围声明（写进 README）：**本 benchmark 测「用开源生理引擎做场景仿真与干预决策的方法改进能力」，不声称临床有效性；临床真实数据赛道单列（license-gated）。**

## 1. 起点：baseline 方法（替代 FVCB 的"基座"）

| task | baseline 方法（随 task 提供） | 典型改进方向 |
|---|---|---|
| `S1-scenario-rollout` | persistence：生命体征保持基线常数 | 时序模型、代理模型、机理 + 数据混合 |
| `A1-intervention-policy` | 不干预（或固定规则） | 搜索、优化、强化学习、规则改进 |
| `C1-multi-organ-consistency` | 原样输出，不修正 | 约束求解、多器官耦合校准、后处理 |
| `L1-clinical-event` | SOFA 类简单评分（若做） | 临床时序模型（license-gated，不随包） |

两条纪律：baseline 确定可复现；`upper − baseline ≥ 0.05`。

## 2. 四个 task

| task id | 内容 | 输入 | 输出 | golden | 主指标 m |
|---|---|---|---|---|---|
| `S1-scenario-rollout` | 初始状态 + 干预 → 未来 T 分钟生命体征轨迹 | 基线状态 + 干预计划 + 时间网格 | 轨迹（HR / MAP / CO / SpO2 / 血气 / 乳酸） | BioGears 参考运行 | 1 − NRMSE 或 Pearson |
| `A1-intervention-policy` | 选干预（升压药 / 输液速率 / 通气）最大化目标 | 场景 + 动作空间 + 目标 | 动作 / 策略序列 | 网格搜索 oracle | 归一化回报 |
| `C1-multi-organ-consistency` | 多器官守恒与耦合一致性 | 带噪声的多器官输出 | 修正后的全身一致状态 | 引擎参考状态 | 1 − NRMSE / 约束满足率 |
| `L1-clinical-event` | 临床事件预测（脓毒症 / 死亡 / 再入院） | 临床时序 | 风险分 | MIMIC-IV / eICU 标签 | AUROC（**license-gated，不随包**） |

首版只做 S1 / A1 / C1 三个 task；L1 放 roadmap。

## 3. 输入 / 输出契约

S1 input：

```json
{"track": "scenario_rollout",
 "baseline": {"age": 35, "sex": "male", "weight_kg": 75,
              "vitals": {"HR": 75, "MAP": 90, "CO": 5.0, "SpO2": 0.98}},
 "intervention": {"type": "hemorrhage", "rate_ml_per_min": 20, "duration_min": 10,
                  "rescue": [{"t_min": 5, "action": "infuse_crystalloid", "rate_ml_per_min": 50}]},
 "horizon_min": 30,
 "output_vars": ["HR", "MAP", "CO", "SpO2", "lactate"]}
```

S1 output：`{"trajectory": {"t_min": [0, 1, ...], "HR": [...], "MAP": [...], "CO": [...], "SpO2": [...], "lactate": [...]}}`
A1 output：`{"actions": [{"t_min": 0, "action": "norepinephrine", "dose": 0.05}, ...]}`
C1 input 增加 `"noisy_state": {...}`，输出：`{"state": {...}, "violations": [{"constraint": "CO = sum(organ flows)", "residual": 0.03}]}`

`infer.py` 签名不变：`python infer.py --input <input.json> --output <prediction.json>`，离线自包含。

## 4. Golden 与锚点

- golden = **固定版本引擎 + 固定场景种子 + 固定步长**的参考运行（轨迹 / 目标值 / 参考一致状态），写入 `golden/<setting>.json`。
- `baseline`（0 点）= 实跑 baseline 方法得到：persistence 轨迹 / 不干预回报 / 原始输出。
- `upper`（1 点）= 引擎两次独立运行（不同随机种子 / 步长 / 求解器容差）的一致性；A1 的 upper = oracle 策略回报。
- 区间纪律同 FVCB；**必须写清**：引擎是简化生理，golden 是"引擎口径的真实"，不是临床真实。

## 5. 评分

`reward_s = clip((m_s − m_baseline_s) / (m_upper_s − m_baseline_s), 0, 1)`，task reward 加权平均。
- S1：m = 各 output_var 的 1 − NRMSE 或 Pearson 的均值
- A1：m = (return − no_intervention) / (oracle − no_intervention)
- C1：m = 1 − NRMSE 或约束满足率
- L1（若做）：AUROC，无 split-half → 用已发表 baseline 作 0 点 / 参考模型作 1 点，**明说是近似**
硬门槛：`submission/method/` + `infer.py`；轨迹长度 / 变量对齐、无 NaN/Inf、物理范围合法；离线可跑。

## 6. 环境、许可、资源

- 镜像：Ubuntu + 固定版本 BioGears / Pulse（agent 阶段）+ `/opt/baseline`（baseline 方法代码）+ Python 科学栈；8 CPU / 64GB / 1 GPU / 12h / storage 20GB。**verifier 阶段不暴露引擎**，迫使 agent 把引擎知识蒸馏进提交的方法。
- 许可：BioGears / Pulse Apache-2.0 可随镜像；**MIMIC-IV / eICU 需 PhysioNet credential + DUA，绝不随包** → 只做"agent 自带数据"的独立赛道，或首版直接不做。
- 数据：引擎自带场景 + 公开验证矩阵；PhysioNet 公开挑战数据作补充（使用前核对条款）。

## 7. 风险

- 简化生理模型 → 审稿会说"这不是真实人体"：定位成 whole-body physiology simulation / intervention benchmark，加 measured 赛道做次要结果。
- "方法改进"被退化成"调引擎"：**infer 阶段离线且不暴露引擎**；引擎只在 agent 阶段可用。
- baseline 太强 / 太弱 → W1 先算区间。
- 临床数据 DUA 与泄漏；L1 只进 roadmap。

## 8. Pilot 与研究问题

- Pilot：S1 用 BioGears 出血 + 补液场景，3 个 settings；先打通「场景 → 参考轨迹 → baseline persistence → agent 改进 → verifier 判」链路。
- 研究问题：agent 能否在 12h 内把场景轨迹预测 / 干预策略相对 baseline 提升到接近引擎复现性上限？

## 9. 与 FVCB 的差异清单

| 项 | FVCB | FVHM |
|---|---|---|
| 起点 | CellGemma（可微、可 LoRA） | baseline 方法 + 引擎（不可微） |
| 任务 | 后训练模型权重 | 改进预测 / 策略 / 一致性方法 |
| 交付 | adapter/checkpoint + infer.py | `method/` + infer.py + report |
| golden | 实测 DE 签名 | 引擎场景参考运行 |
| 0 点 | mean-shift | baseline 方法得分（persistence / 不干预） |
| 1 点 | split-half 重复实验 | 引擎两次独立运行一致性 / oracle 策略 |
| 数据许可 | 公开可随包 | 引擎可随包；临床数据需 DUA、不随包 |
| scorer | 单一口径 | 轨迹 / 回报 / 约束满足率 三种 |
