# Colab M1 冒烟结果（2026-12-06）

## 结论

**通过。** 在 Google Colab 的 CPU runtime 上，从 GitHub tag `v0.2.1` 自动下载代码并跑完 M1 的全部检查；CU 消耗接近 0，未训练模型、未调用 API、未使用本机算力。

## 运行环境

| 项目 | 值 |
|---|---|
| 平台 | Google Colab，Linux-6.6.159+ x86_64 (glibc 2.39) |
| Python | 3.13.18 |
| PyTorch | 2.14.1+cpu（`cuda_available=false`；本项目不需要 GPU） |
| 代码版本 | GitHub tag `v0.2.1`，archive `llm-posttraining-lab-v0.2.1-src.zip` |
| 运行时间（UTC） | 2026-12-06T13:41:07Z |
| 运行耗时 | 约 1 分钟（Colab 单元格计时） |

## 检查结果

| 检查 | 结果 |
|---|---|
| `unittest` | **167 tests OK**（0.620s） |
| `tasks/generate.py` | **tasks=30, seeds=10, leakage=0** |
| `run_cli.py smoke` | **6 tasks**（StubPolicy 冒烟子集），报告已写出 |
| `run_cli.py dataset-check` | **OK (0 violations)** |
| `scripts/verifier_audit_v2.py` | **30/30 references；147/147 mutants rejected；9/9 metamorphic；row_errors=0** |
| `scripts/make_audit_sheet.py` | **table A=30, table B=13, total=43** |

## 证据文件

- 完整控制台日志：`reports/colab_runs/20261206-134256/colab_console.log`
- 运行摘要：`reports/colab_runs/20261206-134256/colab_run_summary.json`
- 本机完整归档（未提交到 git）：`D:\Desktop\MyProjects\AI Forge\Data\20261206-134256-20261206T134826Z-1-001.zip`
- Colab 内的持久化副本：Google Drive `MyDrive/AI_Forge/runs/20261206-134256/`

## 说明

- Colab 虚拟机是临时的；notebook 在结束前把 `reports/`（含日志与摘要）复制到 Google Drive，本机再从 Drive 下载归档到 `Data/`。
- `smoke` 的 6 条是 StubPolicy 冒烟子集；完整 30 条任务的负控制审计由 `verifier_audit_v2` 覆盖，二者不是同一个指标。
- 本次结果是**确定性夹具与负控制检查**，不代表任何模型能力；模型基线属于后续 Batch。
