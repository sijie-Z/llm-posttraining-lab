# LLM Post-training Lab（v0 最小闭环）

[![ci](https://github.com/sijie-Z/llm-posttraining-lab/actions/workflows/ci.yml/badge.svg)](https://github.com/sijie-Z/llm-posttraining-lab/actions/workflows/ci.yml)

Dataset on Hugging Face: https://huggingface.co/datasets/sijieZ/llm-posttraining-benchmark-v0.1

本仓库实现 v2.0 方案 M0–M1 的最小可运行闭环：**多工具业务模拟器 + 确定性 Verifier + 评测 Harness**。
不训练模型、不接 UI；先证明"环境可运行、评分器可信"。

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
python scripts/verifier_audit.py
```

（没有安装为包时，测试与 CLI 通过 `src/` 路径注入运行，无需 `pip install`。）

## 目录

- `src/ailab/`：store / tools / executor / fault / verifier / metrics / harness / policies / cli
- `tasks/seed_states/`：初始状态种子
- `tasks/v0.1/`：任务集（schema：task-v3）
- `tasks/generate.py`：按 template_id 生成 split 与泄漏检查
- `scripts/verifier_audit.py`：Verifier 负控制审计（正确脚本应通过、错误变异应被拒绝）
- `notebooks/colab_m1_smoke.ipynb`：Colab 冒烟 notebook（跑完即断开）
- `tests/`：unittest
- `reports/`：评测输出（JSON + Markdown）

## v0 验收（M1）

- 单元测试 100% 通过（当前 105 个）
- 任务 30 条，覆盖 9 个 task_family（每个 ≥2 条）；10 个种子状态
- `generate.py` 重建 manifest 且泄漏检查 0 违规
- StubPolicy 在 dev split 跑通并产出 `reports/smoke_report.*`
- Verifier 负控制：参考脚本 30/30；可构造错误变异 13/13 被拒绝

## v0 已知限制（如实声明）

1. **hidden_test 不是秘密**：v0 全部任务公开，`hidden_test` 只是约定性留出 split；真正的私有隐藏集从 v1（300 任务版）开始。
2. **Verifier 只做状态判定**：不评价自然语言回答质量（no_tool 任务只要不修改状态即通过），不惩罚被网关拒绝的越权尝试。
3. **人工审核待完成**：M1 门禁要求的人工抽检（≥30 条判定、一致率 ≥90%）尚未由人完成；当前只有 AI 负控制审计。
4. **无模型基线**：smoke 数字来自脚本夹具，不代表任何模型能力。

## License

- Code: MIT (see `LICENSE`).
- Dataset: CC BY 4.0 (see `DATASET_CARD.md`).
