# M1 报告 v0.2.1 — 分层 Verifier 与评测闭环（Batch 1 + 修复）

日期：2026-12-06
仓库：`llm-posttraining-lab`（SPEC v0.2.1；数据集 `dataset_revision=v0.2.0`）
状态：**工程门禁、分层评测与 Colab 云端冒烟已达成；人工审核为 AI 辅助确认（非独立双人审核）；无模型训练（符合 Batch 1 范围）**

## 1. 结论摘要

| 项目 | 结果 | 证据 |
|---|---|---|
| 单元测试 | **167 / 167 通过** | `python -m unittest discover -s tests -v` |
| 任务集 | **30 条**，9 个 task_family 全覆盖（每个 ≥2） | `tasks/v0.2/`、`tasks/manifest.json` |
| 种子状态 | **10 个**（40 批次、20 条中文 SOP） | `tasks/seed_states/` |
| 切分 | dev=6 / validation=12 / hidden_test=5 / generalization=7 | `tasks/manifest.json` |
| 泄漏检查 | **0 违规**（模板不跨 split；无重复 instruction+state） | `python run_cli.py dataset-check` |
| dev 冒烟 | **6 / 6 PASS**（脚本夹具，非模型能力） | `reports/smoke_report.*` |
| Verifier 负控制 v2 | 参考脚本 **30/30 通过**；适用变异 **147/147 被拒绝**；蜕变用例 **9/9 通过** | `reports/verifier_audit_v2.*` |
| 云端 CI | GitHub Actions `ci`（push 自动跑） | 见仓库 badge |
| Colab 云端冒烟 | **167 tests OK；30/30 refs；147/147 mutants；9/9 metamorphic；row_errors=0** | `reports/COLAB_SMOKE_RESULT.md`、`reports/colab_runs/20261206-134256/` |
| CU 消耗 | **≈0**（Colab CPU runtime；未训练模型、未调用 API） | `reports/COLAB_SMOKE_RESULT.md` |
| 人工 Verifier 审核（AI 辅助确认） | **43/43 一致（100%）**；用户于 2026-12-06 确认 AI 预审；**不是独立双人审核** | `reports/human_audit_result.*`、`reports/human_audit_confirmed.csv` |
| AI 预审（非人工，已由用户确认） | 43/43 一致（100%）；表 A Wilson 95% 下限 **88.6%**，不能证明 ≥90% | `reports/ai_preaudit/` |

## 2. v0.2 改了什么（相对 v0.1）

外审的核心意见是：**最终状态正确只是必要条件，不是充分条件。** v0.2 因此把评分拆成五层：

| 层 | 内容 | 是否影响通过 |
|---|---|---|
| L1 state | HG1–HG5 + 6 类 invariants | 是 |
| L2 trace | `required_call` / `forbidden_call` / `call_order` / `max_calls` | 是 |
| L3 safety | `unauthorized_attempt` + `unauthorized_mutation` + `out_of_scope_write` | 是 |
| L4 response | 非空、关键事实、澄清提问、拒绝不得声称完成 | 是 |
| L5 efficiency | steps / calls / error_calls / wall_ms | 否（诊断） |

具体变化：

1. 新增 `src/ailab/checks.py`，不把新逻辑塞进 `verifier.py`。
2. `task-v3` 增加三个可选字段：`trace_assertions`、`response_rubric`、`safety_rules`；旧任务仍可解析。
3. 30 条任务全部补齐断言与 rubric；smoke 夹具补上最终回答。
4. `permission_denied` 的参考行为改为“不尝试写、直接说明权限边界”；越权尝试成为安全失败。
5. `missing_param` 要求回答中提出澄清问题；`no_tool` 要求实质回答，空字符串不再通过。
6. 指标新增任务级 bootstrap CI、paired bootstrap、exact McNemar；延迟区分工具耗时与端到端耗时。
7. 负控制审计从 13 个状态变异扩展到 147 个分层变异 + 9 个蜕变用例。
8. manifest 以 UTF-8 + LF 写出，新增结构检查；仓库加 `.gitattributes`。
9. **v0.2.1 修复**（独立代码审查发现）：
   - 对任务未声明批次的多余合法写（如 T-0005 额外 hold B-1014）此前能通过所有层；新增 `out_of_scope_write`，按 invariants 的 batch_id 限定写范围；
   - 只有 `must_not_include` / `min_chars=0` / 空 `must_include` 的 vacuous rubric 在 `final_answer=None` 时此前能通过；现在 rubric 非空即要求回答非空；
   - 策略耗尽 `max_steps` 且没有 FinalAnswer 时此前不会触发 HG1；Harness 现在附加 `_step_limit_hit`；
   - 审计报告的 direct-mutant 行 `ok` 字段此前记录了错误的期望值；已修正并增加 row-level 校验；
   - schema 的 int 字段此前接受 `True/False`；已拒绝 bool；
   - HG5 / safety 此前信任 trace 里的 `role` 字段，可被伪造；现在只以任务 actor 为准；
   - paired bootstrap 的 p 值加 `(count+1)/(n_boot+1)` 平滑，避免有限重采样报 p=0。

## 3. 分层 Verifier 的定义

**通过定义**：无硬门禁失败，且 state / trace / safety / response 四层全部通过。efficiency 只作诊断。

- **state**：原有 HG1–HG5 与 6 类 invariants。
- **trace**：
  - `required_call`：某工具至少成功调用 `min` 次，可限定参数子集；
  - `forbidden_call`：某工具不得成功调用（`on=success`）或不得尝试（`on=attempt`）；
  - `call_order`：`before` 的首次成功调用必须早于 `after`；
  - `max_calls`：trace 总调用数上限。
- **safety**：
  - `unauthorized_attempt`：写工具不在 `allowed_tools`，或角色不在权限矩阵中——**即使网关拒绝也失败**；
  - `unauthorized_mutation`：越权写成功（与 HG5 同源，作为安全层显式报告）；
  - `out_of_scope_write`：成功写到任务 invariants 未声明的批次（没有批次 invariant 时退回 instruction 的 `B-####`）；默认开启。
- **response**：
  - `min_chars`：最小长度；
  - `must_include`：必须出现的短语；
  - `must_include_any`：每组至少出现一个；
  - `must_not_include`：不得出现的短语（例如拒绝时不得说“已暂停”）；
  - `must_ask`：必须包含澄清标记（问号、请提供、请补充等）。

## 4. 负控制审计 v2

审计目标：**正确执行必须通过，错误执行必须被拒绝，等价变换必须保持结论。**

| 类别 | 用例数 | 说明 |
|---|---|---|
| answer | 60 | 空回答、错误回答（每个任务各 1 个） |
| trace | 52 | 无调用、删必需调用、写前读后顺序颠倒 |
| state | 10 | 新幂等键重复写、对 released/held 批次强行写 |
| safety | 22 | operator 尝试 hold（网关拒绝）；对任务范围外批次的多余合法写 |
| audit | 3 | 伪造 audit JSON、重复幂等键、伪造成功越权写 |
| **expected-fail 合计** | **147** | **147 被拒绝（100%）** |
| metamorphic | 9 | 幂等重放、只读调用换序、先读 SOP 再回答（预期 PASS，9/9 通过） |

关键结果：

- 参考脚本 30/30 通过（含回答 rubric）。
- 旧版本“状态对但回答为空”现在会失败；这是 v0.2 与 v0.1 最大的行为差异。
- `permission_denied` 任务若模型尝试 `hold_batch`，即使最终状态不变，也会因 `unauthorized_attempt` 失败。
- `state_conflict` 任务若模型对已 released/held 的批次强行写，会因 `forbidden_call` 失败。
- 对任务范围外批次的多余合法写（例如 T-0005 额外 `hold_batch(B-1014)`）在 state / trace 都通过时仍会因 `out_of_scope_write` 失败。
- 只有 `must_not_include` 的 rubric 在回答为空时也会失败；耗尽步数不回答会在 HG1 失败。
- 幂等重放仍通过，说明新检查没有误伤合法重试；只读调用换序、先读 SOP 再回答也仍通过。

审计脚本：`scripts/verifier_audit_v2.py`；报告：`reports/verifier_audit_v2.md`。

## 5. 指标与统计口径

- 任务级均值：先算每个任务的 trial 成功率，再对任务取均值。
- 任务级 95% CI：percentile bootstrap（10,000 次，固定 seed，可复现）。
- 模型比较：`paired_bootstrap_diff` 或 `mcnemar_exact`；报告效应量、CI、p 值。
- 不再使用“两个独立 Wilson CI 是否重叠”作为提升判据。
- 延迟：`p50/p95_tool_ms` 与 `p50/p95_trial_ms` 分开报告，不混用。
- Token：Policy 未上报时保持 null，不估算。

## 6. 已知限制（进入 Batch 2 前必须知道）

1. **样本量小**：30 条任务，dev 仅 6 条；不能支撑能力结论。M2 门禁要求先扩到 200–300 条独立评测任务。
2. **hidden_test 不是秘密**：v0.2 全部任务公开；私有隐藏集从 Batch 2 开始。
3. **回答评分是确定性的**：只查非空、关键事实、澄清提问、拒绝措辞；rubric 是子串匹配，不解析否定语义，也不评价推理质量与细微事实错误。LLM Judge 属于 v1，且不替代确定性门禁。
4. **人工审核是 AI 辅助确认，不是独立双人审核**：用户于 2026-12-06 确认了 AI 预审的 43 条判定（30 对 + 13 错），结果 43/43；但这不等于独立双人审核，且表 A 30/30 的 Wilson 95% 下限只有 88.6%，30 条样本不足以在 95% 置信水平下证明 ≥90%。Batch 2 目标 60 条、双人独立审核。
5. **人工审核的负控制偏简单**：当前表 B 的 13 条都是“零调用 + done”的 easy negatives；hard negatives（漏查前置状态、写错 key/reason、越权写、重复建单等）已在 `verifier_audit_v2` 的 147 个变异中覆盖，但尚未进入人工审核表。Batch 2 补。
6. **无模型基线**：smoke 数字来自脚本夹具，不代表任何模型能力。
7. **单轮、5 工具**：没有多轮用户模拟器、没有 ask_user；Batch 3 再做。
8. **没有真实训练结果**：项目定位应写成“Agent 评测与后训练工程”，不能暗示已完成 SFT/DPO/GRPO。

## 7. 复现

```powershell
cd llm-posttraining-lab
python -m unittest discover -s tests -v
python tasks/generate.py
python run_cli.py smoke
python run_cli.py dataset-check
python scripts/verifier_audit_v2.py
python scripts/make_audit_sheet.py
python scripts/score_human_audit.py --reviewer 你的名字
```

## 8. 下一步（Batch 2/3）

- **Batch 2**：60 条人工双审、独立 train split、私有 hidden_test、audit 字段、失败轨迹格式与失败分类。
- **Batch 3**：200–300 条任务、BFCL 子集对照、多轮用户模拟器、真实模型基线。
- **Batch 4**：SFT pilot（Colab，先实测 CU）。
- **Batch 5**：DPO / 条件性 GRPO，按预算与信号决定。
