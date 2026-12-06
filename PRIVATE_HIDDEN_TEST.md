# Private hidden_test（v0.3）

v0.3 的 8 条 `hidden_test` 任务**不进入公开仓库，也不上传 Hugging Face**。它们只存在于本机：

```
D:\Desktop\MyProjects\AI Forge\Data\private_hidden_test\
├─ tasks/T-9001.json ... T-9008.json
├─ seeds/S-901.json ... S-908.json
├─ smoke.json
├─ manifest.json
└─ build_private_hidden_test.py   ← 含私有 base/offset，禁止公开
```

公开仓库只保留：

- `tasks/private_manifest.sha256`：任务/种子/参考脚本的 SHA-256 承诺（不含任务内容）；
- 本说明；
- `scripts/private_eval.py`：从 Data 路径加载并运行私有集。

## 运行

```powershell
cd llm-posttraining-lab
python scripts/private_eval.py
```

默认读取 `..\Data\private_hidden_test`，报告写到该目录的 `reports/private_smoke.*`。也可以显式指定：

```powershell
python scripts/private_eval.py --root "D:\Desktop\MyProjects\AI Forge\Data\private_hidden_test"
```

## 校验哈希承诺

在私有目录下运行（PowerShell）：

```powershell
cd "D:\Desktop\MyProjects\AI Forge\Data\private_hidden_test"
Get-FileHash -Algorithm SHA256 tasks\*.json, seeds\*.json, smoke.json
```

把结果与 `llm-posttraining-lab\tasks\private_manifest.sha256` 对照；任何不一致都说明私有集被改动，旧评测结果作废。

## 纪律

- **不要**把 `Data/private_hidden_test/` 复制进 `llm-posttraining-lab/tasks/`、GitHub 或 HF。
- **不要**在公开报告、issue、PR 中粘贴私有任务原文或完整 trace。
- 私有集是公开模板的实例变体，不是全新任务族；它防的是内容泄露，不是模板污染。
- 每次修改私有任务后，用同目录的 `build_private_hidden_test.py` 重新生成 `manifest.json` 与 `tasks/private_manifest.sha256`，并重跑 `scripts/private_eval.py`。
- `build_private_hidden_test.py` 包含私有 base 任务/offset，**不得**复制进公开仓库、release zip 或 Colab 源包。
