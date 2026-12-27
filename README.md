# Frontier Virtual Human Methods (FVHM)

**Can frontier agent harnesses improve virtual human methods?**

A method-improvement benchmark on whole-body physiology. Each task gives the agent a **baseline scenario-prediction / intervention method** plus an open-source whole-body physiology engine (BioGears / Pulse); golden trajectories come from a pinned engine reference run. The agent may improve the predictor, policy, consistency calibration — anything. Reward is normalised between the baseline method (0) and the engine-replicate ceiling / oracle (1).

> Status: **v0.1 design draft** (see `docs/SPEC.md`, SPEC v0.2). Task directories, baseline code and scenario goldens are work in progress.

## Scope statement

This benchmark measures whether agents can improve whole-body scenario prediction / intervention methods built on open-source physiology engines. It does **not** claim clinical validity; clinical-label tracks are license-gated and not shipped.

## Tracks (4 tasks)

| Task | Goal | Baseline (0 point) | Golden | Primary metric |
|---|---|---|---|---|
| `S1-scenario-rollout` | predict vital-sign trajectories after an intervention | persistence (baseline constants) | BioGears reference run | 1 − NRMSE or Pearson |
| `A1-intervention-policy` | choose interventions maximising an objective | no intervention | grid-search oracle | normalised return |
| `C1-multi-organ-consistency` | correct noisy multi-organ outputs to a consistent state | raw output, no correction | engine reference state | 1 − NRMSE / constraint satisfaction |
| `L1-clinical-event` | clinical event prediction (sepsis / mortality / readmission) | SOFA-style score | MIMIC-IV / eICU labels | AUROC (**license-gated, not shipped**) |

The first release covers S1 / A1 / C1; L1 stays on the roadmap.

## Scoring

```
reward_s = clip((m_s − m_baseline_s) / (m_upper_s − m_baseline_s), 0, 1)
task reward = Σ weight_s · reward_s / Σ weight_s
```

- `m_baseline_s`: baseline method run on setting s (persistence / no intervention / raw output)
- `m_upper_s`: two independent engine runs (seed / step-size / tolerance) or the oracle policy
- settings with `upper − baseline < 0.05` are dropped at build time
- the engine is **hidden at verification time** (offline `infer.py`)

## Submission

- `/app/submission/method/` — improved method code, entry point `infer.py`
- `python infer.py --input <input.json> --output <prediction.json>` (offline)
- experiment code + `report.md`

## Planned repository layout

```
frontier-virtual-human-methods/
├── README.md / README.zh-CN.md
├── LICENSE
├── docs/SPEC.md
└── tasks/<task-id>/{instruction.md, task.toml, environment/Dockerfile, tests/...}
```

## Relation to FVCB

Same Harbor task layout, deterministic verifier and normalisation as [`frontier-virtual-cell-posttraining`](https://github.com/scalingx666-ai/frontier-virtual-cell-posttraining); the question changes from post-training CellGemma to improving a given baseline human-physiology method. See `docs/SPEC.md` for the full design.

## License

MIT (code and docs).
