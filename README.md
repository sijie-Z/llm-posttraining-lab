# LLM Post-training Lab（v0.3.0 Batch 2）

[![ci](https://github.com/sijie-Z/llm-posttraining-lab/actions/workflows/ci.yml/badge.svg)](https://github.com/sijie-Z/llm-posttraining-lab)

Dataset on Hugging Face（v0.2 历史版）: https://huggingface.co/datasets/sijieZ/llm-posttraining-benchmark-v0.2

Colab smoke (one click): https://colab.research.google.com/github/sijie-Z/llm-posttraining-lab/blob/main/notebooks/colab_m1_smoke.ipynb

Colab Phase 4 sampling (one click): https://colab.research.google.com/github/sijie-Z/llm-posttraining-lab/blob/main/notebooks/colab_batch3_sampling.ipynb

本仓库实现 v2.0 方案 M1 的可运行闭环：**多工具业务模拟器 + 分层确定性 Verifier + 评测 Harness**。
v0.3 是 Batch 2 的数据与审核扩展：从 30 条扩到 **60 条**（52 条公开 + 8 条私有 hidden_test），加入 **独立 train split**、**35 条 reference + 25 条 hard-negative 的双人盲审工具**。不训练模型、不接 UI。代码/审核工具当前为 **v0.3.2**（修复审核表单中的 hard-negative 提示词泄露，并把表 B 纳入双审门禁）；数据集 revision 仍为 `v0.3.0`。

- 契约与决策：[SPEC.md](SPEC.md)
- 数据集说明：[DATASET_CARD.md](DATASET_CARD.md)
- 私有 hidden_test 机制：[PRIVATE_HIDDEN_TEST.md](PRIVATE_HIDDEN_TEST.md)
- 执行计划与门禁：见上级目录的 `00_执行计划/`
- 环境：Windows 11 / Python 3.12 / 无第三方依赖（仅标准库）

## 快速开始

```powershell
cd llm-posttraining-lab
python -m unittest discover -s tests -v
python tasks/generate.py
python run_cli.py smoke
python run_cli.py dataset-check
python scripts/verifier_audit_v2.py
```

（没有安装为包时，测试与 CLI 通过 `src/` 路径注入运行，无需 `pip install`。）

生成 Batch 2 审核材料与私有集回放：

```powershell
python scripts/make_audit_sheet.py
python scripts/score_human_audit.py --form-a reports/human_audit_batch2_form_r1.csv --form-b reports/human_audit_batch2_form_r2.csv --key reports/human_audit_batch2_key.json --reviewer-a "审核者A" --reviewer-b "审核者B" --dual
python scripts/private_eval.py
```

## 目录

- `src/ailab/`：store / tools / executor / fault / checks / verifier / metrics / harness / policies / cli
- `tasks/v0.3/`：52 条公开任务（schema：task-v3，`dataset_revision=v0.3.0`）
- `tasks/v0.3/seeds/`：20 个公开种子状态
- `tasks/v0.3/smoke.json`：52 条参考脚本（不进 HF）
- `tasks/v0.3/splits.json`：template_id → split 权威映射
- `tasks/manifest.json`：公开数据集清单（52 条）
- `tasks/private_manifest.sha256`：8 条私有 hidden_test 的哈希承诺（不含内容）
- 私有集构建脚本（不公开）：v0.2 → v0.3 构建脚本同时生成私有 hidden_test，含私有 base/offset，因此只保存在 `Data/private_hidden_test/`；公开仓库只提供 52 条公开任务文件与校验器
- `scripts/verifier_audit_v2.py`：分层负控制审计（状态 / trace / 安全 / 回答 / 审计 + 蜕变用例）
- `scripts/audit_mutants.py`：hard-negative 构造器
- `scripts/make_audit_sheet.py`：生成 35 reference + 25 hard-negative 盲评包（双表）
- `scripts/score_human_audit.py`：单审 + 双审评分、Cohen's kappa、分歧仲裁
- `scripts/private_eval.py`：从 `Data/private_hidden_test/` 或 `Data/batch3_private/` 回放私有集
- `scripts/sample_trajectories.py`：Phase 4 云端真实模型采样（Hermes 工具调用、按 family 统计）
- `notebooks/colab_batch3_sampling.ipynb`：Phase 4 Colab 采样 notebook
- `notebooks/colab_m1_smoke.ipynb`：Colab 冒烟 notebook
- `tests/`：unittest
- `reports/`：评测输出

## v0.3 验收（Batch 2）

- 公开任务 **52 条** + 私有 hidden_test **8 条** = **60 条**；9 个 task_family 全部覆盖，公开集每个 ≥5、总计每个 ≥6。
- 公开切分：**train 12 / dev 8 / validation 16 / generalization 16**；私有 hidden_test 8 条不公开。
- `generate.py` 用 `tasks/v0.3/splits.json` 显式切分；同一 template 不跨 split；泄漏检查 0 违规。
- 分层 Verifier：state / trace / safety / response / efficiency；efficiency 不参与通过判定。
- 负控制审计：参考脚本全部通过；所有适用变异被拒绝；所有蜕变用例通过；无 row_errors。
- 人工审核（Batch 2）：**60 case = 35 reference + 25 hard negative**；双人独立填写，表 A/表 B 均 ≥90%，Cohen's kappa ≥0.60；35/35 的 Wilson 95% 下限 **90.1%**。**当前状态：open**——尚未找到两名独立人类审核者；项目所有者不担任审核人，AI 预审不计入门禁。
- M1 历史人工记录（v0.2，43 case）保留：AI 辅助人工确认 43/43，非独立双人审核，表 A 30/30 的 Wilson 下限 88.6%。

## 私有 hidden_test

8 条私有任务、种子和参考脚本只放在：

`D:\Desktop\MyProjects\AI Forge\Data\private_hidden_test\`

公开仓库只保留 `tasks/private_manifest.sha256` 和 `scripts/private_eval.py`。不要把私有目录复制进 `tasks/`、GitHub 或 Hugging Face。详见 [PRIVATE_HIDDEN_TEST.md](PRIVATE_HIDDEN_TEST.md)。

## Batch 3 / v0.4 数据（Phase 2+3 完成，Phase 4 代码就绪，2026-12-10）

- `tasks/v0.4/`：**260 条公开任务** = 52 个 template group × 5。
  - 200 条评测任务：dev 40 / validation 75 / generalization 85。
  - 60 条训练任务：train 60（12 个独立 group）。
- 私有 hidden_test：**20 条**（4 个 group × 5），只存 `Data/batch3_private/`；公开仓库只提交 `tasks/v0.4/private_manifest.sha256`（41 个文件的哈希承诺）；参考回放 **20/20**。
- Phase 4：真实模型采样脚本与 Colab notebook 已就绪（`scripts/sample_trajectories.py`、`notebooks/colab_batch3_sampling.ipynb`）；云端运行尚未执行，CU 以 Colab UI 为准。
- 52 个 group 中，9 个是 v0.3 base 场景的直接重建，43 个是在同一 5 工具业务域内的新组合/变体（不是 43 个全新领域）；v0.3 场景级重叠仍存在，模板污染未完全消除；报告按 group 口径说明。
- 新增 `template_group` 元数据；切分与泄漏检查按 group，而不是单个 `template_id`；train/eval group 不混用。
- 机器验证：`generate` 0 问题；smoke dev 40/40；四个 split 的 harness 全部 100%；verifier audit 参考 260/260、变异 2062/2062 被拒、蜕变 45/45；私有回放 20/20；总计 **212** 个测试通过。
- **这不是 M2 准入**：M1 人工门禁仍 open；真实模型采样与 CU 实测仍是 Phase 4。详见 [tasks/v0.4/README.md](tasks/v0.4/README.md)、[私有集说明](tasks/v0.4/PRIVATE_HIDDEN_TEST.md) 与上级目录 `00_执行计划/Batch3_计划.md`。

## v0.3 已知限制（如实声明）

1. **样本量仍小**：60 条任务不能支撑能力结论；M2 准入要求 ≥200 条独立评测任务。
2. **私有 hidden_test 是模板实例变体**：它防内容泄露，不防模板污染；不是全新任务族。
3. **回答评分是确定性的**：只检查非空、关键事实、是否提问、是否错误声称完成；rubric 是子串匹配，不解析否定语义，也不评价措辞、推理质量或事实的细微错误。LLM Judge 属于 v1，且不会替代确定性门禁。
4. **人工审核未完成**：Batch 2 的 60 case 双人审核尚未开始（未找到两名独立人类审核者；项目所有者不具备判读能力，不担任审核人）；AI 预审只作第三信号，不计入人工门禁。
5. **无模型基线**：smoke 数字来自脚本夹具，不代表任何模型能力。
6. **单轮、5 工具**：没有多轮用户模拟器、没有 ask_user；这些是 Batch 3 的工作。

## License

- Code: MIT (see `LICENSE`).
- Dataset: CC BY 4.0 (see `DATASET_CARD.md`).
