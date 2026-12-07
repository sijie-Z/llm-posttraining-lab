# 发布指南（GitHub / Hugging Face，工具 v0.3.2 / 数据集 v0.3.0）

当前状态（2026-12-07，代码/审核工具 v0.3.2 / 公开数据集 v0.3.0）：**GitHub 已发布 v0.3.2（tag `v0.3.2`）；HF v0.3 待双人审核完成后发布**

- GitHub：https://github.com/sijie-Z/llm-posttraining-lab （public；Colab notebook 从 tag `v0.3.2` 下载代码）
- Hugging Face 数据集 v0.2（历史）：https://huggingface.co/datasets/sijieZ/llm-posttraining-benchmark-v0.2
- Hugging Face 数据集 v0.1（历史）：https://huggingface.co/datasets/sijieZ/llm-posttraining-benchmark-v0.1
- v0.3 公开集：52 条任务 + 20 个公开种子；8 条私有 hidden_test **不上传**，只在 `Data/private_hidden_test/`。
- 云端执行：GitHub Actions `ci` 在每次 push 时自动跑测试/评测；`publish-hf-dataset` 可手动重发（`HF_TOKEN` 已存入仓库 Secret）。
- 本地不承担测试/评测计算；训练在 Colab。

## 0. 每次发布前

```powershell
cd llm-posttraining-lab
python -m unittest discover -s tests -v
python tasks/generate.py
python run_cli.py smoke
python run_cli.py dataset-check
python scripts/verifier_audit_v2.py
python scripts/make_audit_sheet.py
python scripts/package_release.py
```

打包生成 `releases/llm-posttraining-lab-v0.3.2.zip` 与 `.sha256`。发布前确认：

- `tasks/manifest.json` 与 `git diff` 一致；
- `tasks/v0.3/smoke.json` 覆盖 52 条公开任务；
- `tasks/private_manifest.sha256` 与 `Data/private_hidden_test/` 的实际哈希一致；
- 公开仓库/HF 中没有 `T-900*`、`S-90*` 或私有 smoke 内容。

## 1. GitHub（代码与实验）

第一次已发布；后续只推一个仓库、一次推送。注意：

- 本机有 `github-guard` 全局钩子；出现 `[github-guard]` 拦截时按提示等待，不要绕过，不要拆会话规避。
- 推送前确认 `.cache/`、`Data/private_hidden_test/`、checkpoint、个人路径没有进入仓库（`.gitignore` 已覆盖 `.cache/`；`Data/` 在仓库外）。
- 私有 hidden_test 只提交哈希承诺，不提交内容。

## 2. Hugging Face（数据集）

v0.3 使用独立仓库，保留 v0.2 / v0.1 历史版：

```powershell
hf auth login
python scripts/publish_hf_dataset.py --dry-run
python scripts/publish_hf_dataset.py
```

上传内容（`scripts/publish_hf_dataset.py` 已限定）：

- `tasks/v0.3/*.json`（52 条公开任务）
- `tasks/v0.3/seeds/*.json`（20 个公开种子）
- `tasks/manifest.json`
- `DATASET_CARD.md` + 生成的 README

**不上传**：`tasks/v0.3/smoke.json`、`Data/private_hidden_test/`、私有任务/种子。

Dataset Card 至少包含：来源（自建模板）、许可、生成方式、split 规则、train/dev/validation/generalization 与私有 hidden_test 的区分、hard-negative 审核协议、已知限制（私有集是模板实例变体、60 条样本小）、禁止用途（不得用于真实生产质检决策）。

## 3. 发布检查（对应门禁）

- [ ] 测试全绿；manifest 重建一致；泄漏检查 0。
- [ ] 公开 52 + 私有 8 = 60 条；9 个 family 每个 ≥4（公开集 ≥5）。
- [ ] 分层 Verifier 审计通过：参考全过；所有适用变异被拒；蜕变用例全过；row_errors=0。
- [ ] 双人盲审 60 case：35 reference + 25 hard negative；两名 reviewer 各自的表 A 与表 B 一致率均 ≥90%；Cohen's kappa ≥0.60；分歧全部仲裁。**当前状态：open**；项目所有者不担任审核人，截至 2026-12-07 未找到两名独立人类审核者；AI 预审不计入门禁。
- [ ] 35/35 的 Wilson 95% 下限 90.1%；不得用 30/30 的 88.6% 冒充 ≥90%。
- [ ] 报告中的数字都有 n 与适用的 CI / 配对检验；脚本策略基线明确标注“非模型能力”。
- [ ] 没有未测量效应宣称；没有“私有 hidden_test 是全新任务族”的宣称。
- [ ] Dataset/Model Card 的许可与限制写清楚。
