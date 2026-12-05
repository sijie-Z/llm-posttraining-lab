# 发布指南（GitHub / Hugging Face）

当前状态（2026-12-06）：本机 GitHub CLI 未登录、Hugging Face 无 token，因此**尚未上传**。
本文件给出登录后的一键发布步骤；所有产物先打包在 `releases/`。

## 0. 每次发布前

```powershell
cd llm-posttraining-lab
python -m unittest discover -s tests -v
python tasks/generate.py
python run_cli.py smoke
python run_cli.py dataset-check
python scripts/verifier_audit.py
python scripts/package_release.py
```

打包会生成 `releases/llm-posttraining-lab-v0.1.0.zip` 与同名 `.sha256`。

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

```powershell
hf auth login
# 数据集（任务集 + manifest + Dataset Card）
hf repo create llm-posttraining-benchmark-v0.1 --repo-type dataset
hf upload llm-posttraining-benchmark-v0.1 "tasks" "tasks" --repo-type dataset
hf upload llm-posttraining-benchmark-v0.1 "tasks/manifest.json" "manifest.json" --repo-type dataset
```

Dataset Card 至少包含：来源（自建模板）、许可（代码与数据许可待定，发布前确认）、生成方式、split 规则、已知限制（v0 hidden_test 非秘密）、禁止用途（不得用于真实生产质检决策）。

模型（SFT 完成后再建）：
```powershell
hf repo create qwen-posttraining-lab-sft-v0.1 --repo-type model
# 上传 adapter、tokenizer、Model Card（含基座 revision、训练数据版本、评测数字与置信区间）
```

## 3. 发布检查（对应门禁）

- [ ] 测试全绿；manifest 重建一致；泄漏检查 0。
- [ ] Verifier 负控制审计通过（30/30 参考、13/13 变异）。
- [ ] 报告中的数字都有 n 与 95% CI；脚本策略基线明确标注"非模型能力"。
- [ ] 没有未测量效应宣称；没有 hidden_test 秘密性宣称（v0 不成立）。
- [ ] Dataset/Model Card 的许可与限制写清楚。
