# M1 报告 v0.1 — 可运行基线、可信 Verifier、评测闭环

日期：2026-12-06
仓库：`llm-posttraining-lab`（SPEC v0.1）
状态：**工程门禁已达成；人工审核待完成；无模型训练（符合 v0 范围）**

## 1. 结论摘要

| 项目 | 结果 | 证据 |
|---|---|---|
| 单元测试 | **105 / 105 通过** | `python -m unittest discover -s tests -v` |
| 任务集 | **30 条**，9 个 task_family 全覆盖（每个 ≥2） | `tasks/v0.1/`、`tasks/manifest.json` |
| 种子状态 | **10 个**（40 批次、20 条中文 SOP） | `tasks/seed_states/` |
| 切分 | dev=6 / validation=12 / hidden_test=5 / generalization=7 | `tasks/manifest.json` |
| 泄漏检查 | **0 违规**（模板不跨 split；无重复 instruction+state） | `python run_cli.py dataset-check` |
| dev 冒烟 | **6 / 6 PASS**（脚本夹具，非模型能力） | `reports/smoke_report.*` |
| Verifier 负控制 | 参考脚本 **30/30 通过**；可构造错误变异 **13/13 被拒绝** | `reports/verifier_audit.*` |
| CU 消耗 | **0**（全部本地；Colab 未使用） | — |
| 人工 Verifier 审核 | **未完成（待用户）** | `reports/human_audit_sheet.md` |

## 2. 构建内容

- `src/ailab/store.py`：SQLite 状态库（6 表）、种子装载、快照。
- `src/ailab/tools.py`：5 个工具（查询批次/检测结果/SOP、创建复检、暂停批次），含状态机前置条件与幂等重放。
- `src/ailab/executor.py`：参数校验 → allowed_tools → 角色权限 → 确定性故障注入 → 执行；全量审计；`wall_ms` 实测。
- `src/ailab/fault.py`：timeout / transient_error / data_conflict，确定计数、无副作用。
- `src/ailab/verifier.py`：HG1–HG5 + 6 类机器可验 invariants；通过 = 门禁全过且 invariants 全真。
- `src/ailab/metrics.py`：Wilson CI、Pass@k、Pass^k（附公式）、p50/p95、恢复率；Token 缺失记 null。
- `src/ailab/harness.py` / `cli.py`：策略循环、多次 trial、报告输出；`smoke` / `run` / `dataset-check`。
- `tasks/generate.py`：按 `template_id` 稳定哈希切分（35/25/25/15），manifest（task_id/split/template/sha256）。
- `scripts/verifier_audit.py`：负控制审计（参考通过 + 错误变异拒绝）。

## 3. 数据集

- 9 个 family：single_tool 4、ordered_dependency 4、conditional_branch 3、missing_param 3、tool_fault 4、permission_denied 3、idempotency 3、state_conflict 3、no_tool 3。
- 23 个模板，其中 7 个模板各 2 个实例（参数化变体），同一模板不跨 split。
- 种子批次状态：received 5、inspected 20、held 6、released 6、reinspection_pending 3；检测结果 pass 11 / fail 14 / uncertain 10。
- 故障注入：timeout（attempts 1/2）、transient_error（attempts 2）、data_conflict（attempts 1）。

## 4. Verifier 可信度

**通过定义**：无硬门禁失败（HG1–HG5）且所有 `required_invariants` 为真。

- 负控制结果：30 条参考脚本全部通过；在能够构造"确定性错误"的 13 条任务上，错误变异全部被拒绝（100%）。
- 17 条任务标为 n/a：其 invariants 为 `field_unchanged` / `no_unauthorized_mutation`，种子状态本身已满足；对状态型 Verifier 而言没有可构造的"状态错误"变异。这既是设计结果，也是限制（见 §5）。
- 审计限制：参考脚本是人工编写的夹具，不是模型输出；审计不能替代人工语义审核。

## 5. 已知限制（进入 M2 前必须知道）

1. **不评价自然语言回答**：`no_tool` 任务只要不修改状态即通过；空回答也会通过。语义评分（rubric / LLM Judge）属于 v1。
2. **不惩罚被拒绝的越权尝试**：网关拒绝后状态不变，Verifier 判定通过；"权限违规率"因此应作为诊断指标另行统计（v1 harness 增强）。
3. **hidden_test 不是秘密**：v0 全部任务公开，hidden_test 仅为约定留出；真正的私有隐藏集从 v1 开始。
4. **人工审核未完成**：M1 门禁要求 ≥30 条人工判定、一致率 ≥90%。`reports/human_audit_sheet.md` 已生成，等待填写。
5. **样本量小**：30 条任务，dev 仅 6 条；smoke 成功率 95% CI 为 [0.61, 1.00]，不能用于任何能力结论。
6. **无模型基线**：未接入任何 LLM、未消耗 CU；下一步才是轨迹采样与 SFT。

## 6. 复现

```powershell
cd llm-posttraining-lab
python -m unittest discover -s tests -v
python tasks/generate.py
python run_cli.py smoke
python run_cli.py dataset-check
python scripts/verifier_audit.py
```

## 7. 下一步（对应两周计划 D5–D14）

- D5：完成 `reports/human_audit_sheet.md` 人工抽检（≥30 条），一致率 ≥90% 才进入 SFT。
- D6–D7：任务扩到 60 条（补充模板实例），重跑泄漏检查。
- D8–D9：本地接入 0.5B/1.7B 模型做轨迹采样试跑（不训练），产出采样成功率。
- D10：Colab 冒烟一次（≤5 CU），记录 CU 单价；用用户提供的 notebook 链接运行（本机无法代登录）。
- D11–D14：写 SFT 数据管线；按 `00_执行计划/` 三张表修订预算与门禁。
