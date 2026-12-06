# 发布指南（GitHub / Hugging Face）

当前状态（2026-12-06，代码 v0.2.1 / 数据集 v0.2.0）：**已发布**

- GitHub：https://github.com/sijie-Z/llm-posttraining-lab （public；CI 已通过）
- Hugging Face 数据集 v0.2：https://huggingface.co/datasets/sijieZ/llm-posttraining-benchmark-v0.2
- Hugging Face 数据集 v0.1（历史）：https://huggingface.co/datasets/sijieZ/llm-posttraining-benchmark-v0.1
- 云端执行：GitHub Actions `ci` 在每次 push 时自动跑测试/评测；`publish-hf-dataset` 可手动重发（`HF_TOKEN` 已存入仓库 Secret）。
- 本地不再承担测试/评测计算；训练在 Colab。

本文件保留为重新发布/迁移时的步骤。

## 0. 每次发布前

```powershell
cd llm-posttraining-lab
python -m unittest discover -s tests -v
python tasks/generate.py
python run_cli.py smoke
python run_cli.py dataset-check
python scripts/verifier_audit_v2.py
python scripts/package_release.py
```

打包会生成 `releases/llm-posttraining-lab-v0.2.1.zip` 与同名 `.sha256`。

## 1. GitHub（代码与实验）

```powershell
gh auth login
cd llm-posttraining-lab
git init
git add .
git commit -m "M1: verifiable multi-tool task environment, deterministic verifier, evaluation harness"
gh repo create llm-posttraining-lab --public --source=. --remote=origin --push
```

注意：
- 本机有 `github-guard` 全局钩子，若出现 `[github-guard]` 拦截，按提示等待，不要绕过。
- 只推一个仓库、一次推送；不要在短时间内连续重试。
- 推送前确认 `.cache/`、checkpoint、个人路径没有进入仓库（.gitignore 已覆盖）。
- 仓库描述建议：`A small, verifiable Chinese LLM post-training lab: multi-tool task simulator, deterministic verifier, and evaluation harness.`

## 2. Hugging Face（数据集 / 之后的模型）

v0.2 使用独立仓库，保留 v0.1 历史版：

```powershell
hf auth login
hf repo create llm-posttraining-benchmark-v0.2 --repo-type dataset
```

实际发布由 `scripts/publish_hf_dataset.py` 或 git clone/push 完成；上传内容包括 `tasks/v0.2/*.json`、`tasks/seed_states/*.json`、`tasks/manifest.json`、`DATASET_CARD.md` 与生成的 README。smoke 参考脚本不上传。

Dataset Card 至少包含：来源（自建模板）、许可、生成方式、split 规则、新增的 trace/response/safety 字段、已知限制（v0.2 hidden_test 非秘密）、禁止用途（不得用于真实生产质检决策）。

模型（SFT 完成后再建）：
```powershell
hf repo create qwen-posttraining-lab-sft-v0.1 --repo-type model
# 上传 adapter、tokenizer、Model Card（含基座 revision、训练数据版本、评测数字与置信区间）
```

## 3. 发布检查（对应门禁）

- [ ] 测试全绿；manifest 重建一致；泄漏检查 0。
- [ ] 分层 Verifier 审计通过（参考 30/30；变异 147/147；蜕变 9/9）。
- [ ] 报告中的数字都有 n 与适用的 CI / 配对检验；脚本策略基线明确标注“非模型能力”。
- [ ] 没有未测量效应宣称；没有 hidden_test 秘密性宣称（v0.2 不成立）。
- [ ] Dataset/Model Card 的许可与限制写清楚。
