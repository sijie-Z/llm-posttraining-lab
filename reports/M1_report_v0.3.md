# M1 报告 v0.3.0 — Batch 2 数据扩展与审核工具

日期：2026-12-06（工具更新 2026-12-07）
仓库：`llm-posttraining-lab`（SPEC v0.3.0；公开数据集 `dataset_revision=v0.3.0`；代码/审核工具 v0.3.2）
状态：**数据/评测/审核工具已实现并通过自测；双人人工审核待完成；无模型训练**

## 1. 结论摘要

| 项目 | 结果 | 证据 |
|---|---|---|
| 任务总量 | **60 条** = 52 条公开 + 8 条私有 hidden_test | `tasks/v0.3/`、`Data/private_hidden_test/` |
| 公开切分 | **train 12 / dev 8 / validation 16 / generalization 16** | `tasks/v0.3/splits.json`、`tasks/manifest.json` |
| 9 个 family | 公开集每个 ≥5；含私有集每个 ≥6 | `tasks/manifest.json` |
| 公开种子 | **20 个**（10 个原始 + 10 个 v0.3 克隆） | `tasks/v0.3/seeds/` |
| 泄漏检查 | **0 违规**；manifest 可确定性重建 | `python tasks/generate.py` |
| dev 冒烟 | **8 / 8 PASS**（StubPolicy，非模型能力） | `reports/smoke_report.*` |
| 分层 Verifier 审计 | 参考 **52/52**；适用变异 **361/361 被拒**；蜕变 **14/14**；`row_errors=0` | `reports/verifier_audit_v2.*` |
| 私有 hidden 回放 | **8 / 8 PASS**；哈希承诺 17 个文件 | `scripts/private_eval.py`、`tasks/private_manifest.sha256` |
| 单元测试 | **193 / 193 通过** | `python -m unittest discover -s tests` |
| 双人盲审 | **60 case = 35 reference + 25 hard negative**；盲表 case_id 为不透明 `C-…`，不泄露表/task/negative kind；双审评分 + 仲裁已用合成表单端到端验证；**人工审核未完成** | `scripts/make_audit_sheet.py`、`scripts/score_human_audit.py`、`tests/test_dual_review.py` |
| AI 预审（第三信号） | **60/60** 与 expected 一致（表 A 35/35、表 B 25/25）；`eligible_for_human_gate=False`；模型名未记录 | `reports/ai_preaudit/chatgpt_v032/结果记录.md` |
| CU 消耗 | **≈0**（未训练、未调用 API） | — |

## 2. v0.3 改了什么

1. **60 条任务**：v0.2 的 30 条模板实例复制到 v0.3；新增 22 条公开克隆 + 8 条私有克隆。
2. **独立 train split**：12 条 train 使用新 `template_id` 与新种子，不进入 eval；切分由 `tasks/v0.3/splits.json` 显式控制，不再用哈希随机。
3. **私有 hidden_test**：8 条任务、8 个种子、参考脚本只放 `Data/private_hidden_test/`；公开仓库只提交 `tasks/private_manifest.sha256` 哈希承诺与 `scripts/private_eval.py`。
4. **hard negatives**：新增错误幂等键/原因、漏前置读取、越权写、范围外成功写、重复复检等构造器；`verifier_audit_v2.py` 的变异数从 147 扩到 361，全部被拒。人工审核包的负控制参数使用业务化文本与打散的键号（0181–0195 区间，如 `hold-2026-018x`、`质量异常需暂停`），**不含** `audit-unauth`、`audit-scope-out`、`-alt`、`-extra` 等提示词，避免审核人靠字符串识错。
5. **双人盲审**：`make_audit_sheet.py` 生成 35 A + 25 B；`score_human_audit.py` 支持双 reviewer、Cohen's kappa、分歧仲裁与 hard-negative 分类。
6. **统计口径修正**：35/35 的 Wilson 95% 下限为 **90.1%**；30/30 只有 88.6%，不再用 30 条声称 ≥90%。

## 3. 公开/私有边界

- 公开：`tasks/v0.3/*.json`（52 条）、`tasks/v0.3/seeds/*.json`（20 个）、`tasks/v0.3/smoke.json`（52 条参考脚本，**不上传 HF**）、`tasks/v0.3/splits.json`、`tasks/manifest.json`。
- 私有：`Data/private_hidden_test/`（8 条任务、8 个种子、参考脚本、私有报告）。
- 公开承诺：`tasks/private_manifest.sha256`（17 个文件的 SHA-256；不含任务内容）。
- 私有集是公开模板的实例变体，不是全新任务族；它防内容泄露，不防模板污染。

## 4. 人工审核（Batch 2 门禁）

- 60 case：35 条 reference（表 A）+ 25 条 hard negative（表 B）。
- 两名独立 reviewer 各自填写盲评表；表里不显示 Verifier 判定、表 A/B 标签、task_id、negative kind。
- 盲表 case_id 使用 `C-<sha256(case_key)[:10]>` 不透明 ID；内部 `case_key`（`A-<task_id>` / `B-<task_id>-<kind>`）只存在于 key 文件，表单本身不含 `T-0xxx` 或负控制类型字样。
- 门禁：两名 reviewer 各自在表 A（35 reference）与表 B（25 hard negative）上的 expected 一致率均 ≥90%；Cohen's kappa ≥0.60；所有分歧完成仲裁；无 Verifier error。表 B 低于 85% 也触发止损。
- 全选“对”的退化表单（表 A 35/35、表 B 0/25）会被表 B 门槛拒绝；双审门禁不再只检查表 A。
- 35/35 的 Wilson 95% 下限 90.1%，满足“95% 水平下 ≥90%”的样本量要求。
- 项目所有者（作者本人）不具备该领域判读能力，明确不担任审核人；截至 2026-12-07 尚未找到两名独立人类审核者。
- AI 预审（ChatGPT 或其他模型）只作第三信号，不计入双人门禁；即使 AI 判 60/60，也不能写成“人工审核通过”。
- 2026-12-10 已完成一次 ChatGPT AI 预审：60/60（表 A 35/35、表 B 25/25）；仅第三信号，人工门禁仍 **open**。
- 因此 M1 人工门禁状态：**open**。本报告不宣称人工门禁已通过；技术项通过不等于 M1 整体通过。

## 5. 已知限制

1. 60 条任务仍不能支撑能力结论；M2 准入要求 ≥200 条独立评测任务。
2. 私有 hidden_test 是公开模板的实例变体，不是全新任务族。
3. 回答评分是确定性 rubric；不评价推理质量、细微事实错误或多轮对话。
4. 无模型基线；smoke 数字来自脚本夹具。
5. 双人审核尚未完成；本报告不宣称人工门禁已通过。

## 6. 复现

```powershell
cd llm-posttraining-lab
python -m unittest discover -s tests -v
python tasks/generate.py
python run_cli.py smoke
python run_cli.py dataset-check
python scripts/verifier_audit_v2.py
python scripts/private_eval.py
python scripts/make_audit_sheet.py
```

## 7. 下一步

1. 继续寻找两名独立人类审核者；在找到之前，M1 人工门禁保持 open，不宣称通过。
2. ChatGPT AI 预审已完成（2026-12-10，模型名未记录）：60/60；记录为 `ai-preaudit` 第三信号，结果不计入双人门禁。
3. 补云端证据：GitHub Actions 干净环境 3 次、Colab v0.3.2 冒烟。
4. 人工门禁通过后才发布 HF v0.3（只上传 52 条公开任务 + 20 个公开种子）；否则只保留 GitHub 代码/工具与“human gate pending”状态。
5. Batch 3：200–300 条独立评测任务、私有隐藏集、模型基线。**预备（2026-12-10）：v0.4 已有 260 条公开任务（200 eval + 60 train，52 个 group），机器审计通过；尚未正式准入。**
