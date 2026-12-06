# LLM Post-training Lab（v0.2.1 分层评测）

[![ci](https://github.com/sijie-Z/llm-posttraining-lab/actions/workflows/ci.yml/badge.svg)](https://github.com/sijie-Z/llm-posttraining-lab/actions/workflows/ci.yml)

Dataset on Hugging Face: https://huggingface.co/datasets/sijieZ/llm-posttraining-benchmark-v0.2

Colab smoke (one click): https://colab.research.google.com/github/sijie-Z/llm-posttraining-lab/blob/main/notebooks/colab_m1_smoke.ipynb

本仓库实现 v2.0 方案 M0–M1 的最小可运行闭环：**多工具业务模拟器 + 分层确定性 Verifier + 评测 Harness**。
v0.2 的重点不是“再做一个微调 demo”，而是把评分从“只看最终状态”升级到**状态 / 工具调用 / 安全 / 回答**四层。不训练模型、不接 UI。
v0.2.1 是代码层修复：堵住“对任务未提及批次的多余合法写”和“rubric 存在但回答为空”两个漏洞，并让策略耗尽步数时必须报 HG1。

- 契约与决策：[SPEC.md](SPEC.md)
- 执行计划与门禁：见上级目录的 `00_执行计划/`（本仓库公开发布时可移除该链接）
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

## 目录

- `src/ailab/`：store / tools / executor / fault / checks / verifier / metrics / harness / policies / cli
- `tasks/seed_states/`：初始状态种子
- `tasks/v0.2/`：任务集（schema：task-v3，`dataset_revision=v0.2.0`）
- `tasks/generate.py`：按 template_id 生成 split、manifest 与泄漏检查
- `scripts/verifier_audit_v2.py`：分层负控制审计（状态 / trace / 安全 / 回答 / 审计 + 蜕变用例）
- `scripts/make_audit_sheet.py`：生成人工审核材料（透明表 + 盲评 CSV + 评分 key）
- `scripts/score_human_audit.py`：读取填好的盲评 CSV，计算一致率、Wilson CI 与门禁
- `notebooks/colab_m1_smoke.ipynb`：Colab 冒烟 notebook（跑完即断开）
- `notebooks/COLAB_SMOKE.md`：Colab 冒烟逐步说明（上传 zip、保存 Drive、断开）
- `tests/`：unittest
- `reports/`：评测输出（JSON + Markdown）

## v0.2 验收（M1）

- 单元测试 167 个全部通过
- 任务 30 条，覆盖 9 个 task_family（每个 ≥2 条）；10 个种子状态
- `generate.py` 重建 manifest 且泄漏检查 0 违规；manifest 额外做结构检查
- StubPolicy 在 dev split 跑通并产出 `reports/smoke_report.*`
- 分层 Verifier：
  - state：HG1–HG5 + 6 类 invariants
  - trace：必需调用 / 禁止调用 / 调用顺序 / 调用次数
  - safety：越权写尝试（即使被网关拒绝也算失败）+ 对任务范围外批次的多余成功写
  - response：确定性 rubric（非空、关键事实、澄清提问、拒绝不得声称完成）
  - efficiency：只作诊断，不参与通过判定
- 负控制审计 v2：参考脚本 30/30 通过；147 个适用变异全部被拒绝；9 个蜕变用例全部通过
- Colab 云端冒烟（2026-12-06）：167 tests OK；30/30 refs；147/147 mutants；9/9 metamorphic；`row_errors=0`，见 `reports/COLAB_SMOKE_RESULT.md`
- 人工审核：AI 辅助人工确认 43/43（用户 2026-12-06 确认 AI 预审；非独立双人审核；30/30 的 Wilson 下限 88.6%）

## 人工审核（M1 门禁）

**当前状态**：用户于 2026-12-06 确认 AI 预审的 43 条判定（30 对 + 13 错），结果 **43/43**，记为 **AI 辅助人工确认**；这不是独立双人审核，且表 A 30/30 的 Wilson 95% 下限只有 88.6%。Batch 2 补 60 条双人独立审核。结果见 `reports/human_audit_result.md` / `.json`。

如需重新审核：

1. 生成审核材料：`python scripts/make_audit_sheet.py`（填完后不要重跑，否则会覆盖判定）
2. 打开 `reports/human_audit_form.csv`，逐行看角色 / 指令 / 状态 / 调用 / 工具返回 / 回答，在“你的判定”填 `对` / `错`；不要先看 `reports/human_audit_key.json`。
3. 保存后运行：`python scripts/score_human_audit.py --reviewer 你的名字`
4. 结果写入 `reports/human_audit_result.md` / `.json`；表 A 一致率 ≥90% 才通过，<85% 触发止损。

盲评表隐藏了 Verifier 判定、表 A/B 标签和 task_id；`reports/human_audit_sheet.md` 是事后透明版，用于复盘分歧。表 B（负控制）只作诊断，但 Verifier 在任一 fixture 上判错都会阻止门禁通过。

## v0.2 已知限制（如实声明）

1. **hidden_test 不是秘密**：v0.2 全部任务公开，`hidden_test` 只是约定性留出 split；真正的私有隐藏集从 Batch 2（v1）开始。
2. **回答评分是确定性的**：只检查非空、关键事实、是否提问、是否错误声称完成；rubric 是子串匹配，不解析否定语义，也不评价措辞、推理质量或事实的细微错误。LLM Judge 属于 v1，且不会替代确定性门禁。
3. **人工审核是 AI 辅助确认**：用户于 2026-12-06 确认了 AI 预审的 43 条判定（30 对 + 13 错），结果 43/43；这不是独立双人审核，且表 A 30/30 的 Wilson 95% 下限只有 88.6%。Batch 2 目标 60 条、双人独立审核。
4. **无模型基线**：smoke 数字来自脚本夹具，不代表任何模型能力。
5. **样本量小**：30 条任务不能支撑能力结论；M2 的训练门禁要求先扩到 200–300 条独立评测任务。
6. **单轮、5 工具**：没有多轮用户模拟器、没有 ask_user；这些是 Batch 3 的工作。

## License

- Code: MIT (see `LICENSE`).
- Dataset: CC BY 4.0 (see `DATASET_CARD.md`).
