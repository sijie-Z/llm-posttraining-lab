# Dataset Card — llm-posttraining-benchmark v0.3.0

## 摘要

`llm-posttraining-benchmark` v0.3.0 是一个**小型、可执行、带分层确定性评分器**的中文多工具任务集，模拟工业质量处理工作流（批次质检、检测结果、SOP、复检、暂停批次）。它用于开发与验证 LLM 后训练 / Agent 工具调用评测的 harness，而不是真实生产质检数据。

- 语言：中文
- 任务数：**60 条**（52 条公开 + 8 条私有 hidden_test）
- 公开种子状态：20 个（10 个 v0.2 原始 + 10 个 v0.3 克隆；另 8 个私有种子不公开）
- Schema：`tasks/v0.3/T-*.json`（task-v3，`dataset_revision=v0.3.0`）
- 清单：`tasks/manifest.json`（公开 52 条；task_id / split / template_id / sha256）
- 切分表：`tasks/v0.3/splits.json`（template_id → split）
- 私有承诺：`tasks/private_manifest.sha256`（只含哈希，不含任务内容）
- 生成器/校验器：`tasks/generate.py`（重建 manifest、切分校验与泄漏检查）；v0.3 公开任务文件随仓库提供。构建脚本因同时生成私有 hidden_test（含私有 base/offset），不公开。

## v0.3 新增内容

1. **从 30 条扩到 60 条**：9 个 family 全部 ≥4 条；公开任务 52 条，私有 hidden_test 8 条。
2. **独立 train split**：12 条 train 模板只用于 SFT 语料生成，不进入 eval；不能从 eval 任务随机划。
3. **私有 hidden_test**：8 条任务、8 个种子、参考脚本放在 `Data/private_hidden_test/`，不进入 GitHub/HF；仓库只保留哈希承诺与 `scripts/private_eval.py` 加载器。
4. **双人盲审工具**：`scripts/make_audit_sheet.py` 生成 35 条 reference + 25 条 hard-negative 的盲评包；`scripts/score_human_audit.py` 支持双 reviewer、Cohen's kappa 与分歧仲裁。
5. **hard negatives**：错误幂等键/原因、漏前置读取、越权写、范围外成功写、重复复检等，均带真实状态/trace/工具返回/回答。

## 切分（公开）

| split | 数量 | 用途 |
|---|---:|---|
| train | 12 | 独立训练模板；不用于 eval |
| dev | 8 | 开发/冒烟 |
| validation | 16 | 调参/门禁 |
| generalization | 16 | 泛化检查 |
| **公开合计** | **52** | |
| hidden_test | 8 | **私有，不公开** |
| **总计** | **60** | |

切分按 `template_id` 分组，同一模板不跨 split；`tasks/v0.3/splits.json` 是权威映射。v0.2 的 5 条旧 `hidden_test` 已转为公开的 validation/generalization；v0.3 的 `hidden_test` 是全新私有任务。

## 任务类型（9 族）

`single_tool`、`ordered_dependency`、`conditional_branch`、`missing_param`、`tool_fault`、`permission_denied`、`idempotency`、`state_conflict`、`no_tool`。

每条任务包含：中文指令、执行角色、初始状态引用、允许工具、机器可验的 `required_invariants`、可选的确定性故障注入、最大步数，以及 `trace_assertions` / `response_rubric` / `safety_rules`。

## 构造方式

- v0.2 的 30 条任务作为模板实例复制到 v0.3；新增 22 条公开克隆与 8 条私有克隆。
- 克隆使用新 `task_id`、新 `template_id`、新种子 ID（公开 +1000；私有 +8000），状态/检测结论与基础任务一致；这是**模板实例扩展**，不是新领域。
- 任务与种子均为本项目人工/模板编写，**不含真实企业数据、不含个人信息**。
- 评分器为确定性状态 + trace + 回答检查，不评价措辞或推理质量。

## 私有 hidden_test

- 内容位置：`D:\Desktop\MyProjects\AI Forge\Data\private_hidden_test\`
- 公开仓库只提交 `tasks/private_manifest.sha256`（任务/种子/参考脚本哈希）和加载器 `scripts/private_eval.py`。
- 私有任务不会进入 `tasks/`、GitHub 或 HF 数据集；运行 `scripts/private_eval.py` 时从 Data 读取。
- 注意：私有任务是公开模板的实例变体，不是完全未见过的任务族；这限制了它抵抗模板污染的能力。

## 已知限制

1. 60 条任务仍不足以支撑能力结论；M2 准入要求 ≥200 条独立评测任务。
2. 私有 hidden_test 是模板实例变体，不是全新任务族。
3. 回答评分只做确定性 rubric；子串匹配不解析否定语义，语义质量、细微事实错误与多轮对话尚未覆盖。
4. 领域为合成的工业质检流程，不代表真实产线复杂度。
5. 无多轮用户模拟器、无 ask_user / respond_to_user 工具。
6. 双人独立审核仍在进行；AI 预审不计入人工门禁。

## 许可

- 代码许可：MIT（见仓库 `LICENSE`）。
- 数据许可：CC BY 4.0（任务文本为本项目原创）。
- 禁止用途：不得将本数据集或其评测结果用于真实生产质检决策；不得声称本数据集代表真实企业流程。

## 版本与可复现

- `dataset_revision`: `v0.3.0`（写入每条公开/私有任务与 manifest）
- manifest 含每个任务文件的 SHA-256；`python tasks/generate.py` 可确定性重建（UTF-8 + LF）。
- v0.2 数据集保留在 https://huggingface.co/datasets/sijieZ/llm-posttraining-benchmark-v0.2
- 评测结果见 `reports/M1_report_v0.2.md`、`reports/verifier_audit_v2.md` 与 Batch 2 报告。
