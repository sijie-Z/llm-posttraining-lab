# Dataset Card — llm-posttraining-benchmark v0.1.0

## 摘要

`llm-posttraining-benchmark` v0.1.0 是一个**小型、可执行、带确定性评分器**的中文多工具任务集，模拟工业质量处理工作流（批次质检、检测结果、SOP、复检、暂停批次）。它用于开发与验证 LLM 后训练 / Agent 工具调用评测的 harness，而不是真实生产质检数据。

- 语言：中文
- 任务数：30（v0.1.0）
- 状态种子：10 个（40 个批次、20 条 SOP）
- Schema：[`tasks/v0.1/T-*.json`](tasks/v0.1)（task-v3）
- 清单：[`tasks/manifest.json`](tasks/manifest.json)（task_id / split / template_id / sha256）
- 生成器：[`tasks/generate.py`](tasks/generate.py)
- 评测代码：[`src/ailab/`](src/ailab)

## 任务类型（9 族）

`single_tool`、`ordered_dependency`、`conditional_branch`、`missing_param`、`tool_fault`、`permission_denied`、`idempotency`、`state_conflict`、`no_tool`。

每个任务包含：中文指令、执行角色、初始状态引用、允许工具、机器可验的 required invariants、可选的确定性故障注入、最大步数。

## 切分

| split | 任务数 | 说明 |
|---|---|---|
| dev | 6 | 开发/冒烟 |
| validation | 12 | 消融与门禁 |
| hidden_test | 5 | 约定留出（**v0.1 中不是秘密**，全部任务公开） |
| generalization | 7 | 泛化检查 |

切分按 `template_id` 分组，同一模板不跨 split；重复 instruction+state 检查为 0。v1 起将维护真正的私有隐藏集。

## 构造方式

- 任务与种子均为本项目人工/模板编写，**不含真实企业数据、不含个人信息**。
- 评分器为确定性状态检查（final state + trace），不评价自然语言回答质量。
- 故障注入（timeout / transient_error / data_conflict）与幂等键设计用于测试错误恢复与副作用控制。

## 已知限制

1. 样本量小（30 条），不能支撑能力结论。
2. hidden_test 非秘密；公开后可能被后续模型污染（v1 解决）。
3. Verifier 只做状态判定；语义评分与"越权尝试惩罚"尚未实现。
4. 领域为合成的工业质检流程，不代表真实产线复杂度。

## 许可

- 代码许可：**待定**（发布前由仓库所有者选择，例如 MIT / Apache-2.0）。
- 数据许可：**待定**（建议 CC BY 4.0；任务文本为本项目原创）。
- 禁止用途：不得将本数据集或其评测结果用于真实生产质检决策；不得声称本数据集代表真实企业流程。

## 版本与可复现

- `dataset_revision`: `v0.1.0`（写入每条任务与 manifest）
- manifest 含每个任务文件的 SHA-256；`python tasks/generate.py` 可确定性重建。
- 评测结果见 [`reports/M1_report_v0.1.md`](reports/M1_report_v0.1.md)。
