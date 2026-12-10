# Batch 3 / v0.4 公开任务（Phase 2 完成）

状态：**M2 预备数据，不是 M2 准入，未发布。**

- **260 条公开任务** = 52 个 template group × 5 个实例。
  - **200 条评测任务**：dev 40 / validation 75 / generalization 85。
  - **60 条训练任务**：train 60（12 个独立 group）。
- 9 个 family 全覆盖；每个 family 25–35 条。
- `template_group` 是切分与泄漏检查的单位；同一 group 的 5 个实例在同一 split，group 不跨 train/eval。
- 数据集 revision：`v0.4.0`；任务 schema 仍是 `task-v3`。
- 52 个 group 中：9 个是把 v0.3 的 base 场景在 v0.4 上直接重建，43 个是在同一 5 工具业务域内的新组合/变体（不是 43 个全新领域）。**v0.3 场景级重叠仍然存在，模板污染没有被完全消除**；报告按 group 口径说明，不把 260 条说成 260 个独立场景。
- 私有 hidden_test：**20 条**（4 个 group × 5），只存 `Data/batch3_private/`；公开仓库只提交 `tasks/v0.4/private_manifest.sha256`（41 个文件的哈希承诺）；2026-12-10 回放 **20/20**。真实模型采样与 CU 实测（Phase 4）尚未做；见 `00_执行计划/Batch3_计划.md`。

## 验证命令

PowerShell：

```powershell
$env:AILAB_TASKS_VERSION = "v0.4"
python tasks/generate.py
python run_cli.py smoke
python scripts/verifier_audit_v2.py
```

Bash / CI：

```bash
AILAB_TASKS_VERSION=v0.4 python tasks/generate.py
AILAB_TASKS_VERSION=v0.4 python run_cli.py smoke
AILAB_TASKS_VERSION=v0.4 python scripts/verifier_audit_v2.py
```

2026-12-10 实测：

- `generate`：tasks=260 seeds=260 leakage=0；train 60 / dev 40 / validation 75 / generalization 85。
- smoke：dev 40/40；四个 split 的 harness 分别 60/40/75/85，全部 100%。
- verifier audit v2：参考 **260/260**；变异 **2062/2062 被拒**；蜕变 **45/45**；row_errors=0。
- 私有回放：哈希承诺 **41/41** 文件匹配；参考 **20/20 PASS**（报告在 `Data/batch3_private/reports/`，不进公开仓库）。
- 单元测试：**213/213**（v0.3 的 193 + v0.4 的 20）。

## Phase 4 采样（云端，代码就绪）

- `scripts/sample_trajectories.py`：真实模型在 v0.4 train split 采样；默认 `Qwen/Qwen2.5-1.5B-Instruct`，每任务 8 次、温度 0.8；使用 Qwen chat template 的 `tools` 参数，并保留裸 JSON 解析回退。
- 基线：`Qwen/Qwen2.5-3B-Instruct` 在 200 条 eval（dev+validation+generalization）×2 次；用 `--splits dev,validation,generalization`。
- `notebooks/colab_batch3_sampling.ipynb`：Colab 一键；先 dry-run + 3 条 smoke，再跑 full。
- 本地 dry-run 60/60 通过（只验证管线，不是模型能力）。
- 输出 `summary.json/md`、`attempts.jsonl`、`trajectories_passed.jsonl`，写到 `Data/batch3_sampling/<run-id>/`；**每完成一个任务就写盘**。
- 断线后重跑加 `--resume`，会跳过已完成全部 attempts 的任务；Colab 的 `RESUME_RUN_ID` 可续到同一 run 目录。
- 云端运行尚未执行；CU 以 Colab UI 为准，`summary.json` 记录 GPU-hours。

## 生成

```powershell
python scripts/build_batch3_tasks.py
```

- `tasks/v0.4/`：260 条任务、260 个 seed、smoke、splits。
- 生成器只写公开任务，不含私有 offset；`manifest.json` 由 `tasks/generate.py` 重建。
- 场景目录与 5 实例/组的参数在 `scripts/build_batch3_tasks.py` 与 `scripts/batch3_scenarios.py` 中；`splits.json` 是 group → split 的权威映射。

## 不做什么

- 不把这 260 条说成 M2 已通过；M1 人工门禁仍 open。
- 不宣称模板污染已消除：43 个新 group 多数是同一 5 工具业务域的组合变体；真正的跨域独立性要等新工具/新领域（Batch 4 以后）。
- 不宣称新任务有人工审核；它们只有机器负控制审计。
- 不上传 Hugging Face，不进入 SFT。
- 不把 43 个新 group 之外的 9 个重建 group 当成全新场景；报告中按 group 口径说明。
