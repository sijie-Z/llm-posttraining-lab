# v0.4 private hidden_test

- **20 条私有任务** = 4 个 group × 5；family 覆盖 `ordered_dependency`、`missing_param`、`tool_fault`、`no_tool`。
- 内容只存在：
  `D:\Desktop\MyProjects\AI Forge\Data\batch3_private\`
  （`tasks/T-9701..T-9720`、`seeds/S-9701..S-9720`、`smoke.json`、`manifest.json`）。
- 公开仓库只提交 `tasks/v0.4/private_manifest.sha256`：41 个文件的 SHA-256（20 任务 + 20 种子 + smoke），不含任务内容。
- **不要把私有任务、种子、smoke 复制进 `tasks/v0.4`、GitHub、Hugging Face 或训练数据。**

## 回放

在 `llm-posttraining-lab` 目录：

```powershell
python scripts/private_eval.py --root "../Data/batch3_private" --manifest tasks/v0.4/private_manifest.sha256
```

2026-12-10 实测：

- 哈希承诺：41 个文件全部匹配；
- 私有参考回放：**20/20 PASS**；
- 报告写到 `Data/batch3_private/reports/private_smoke.*`，不进入公开仓库。

## 限制

- 私有集仍是同一 5 工具业务域的模板实例变体，不是全新任务族；它防内容泄露，不防模板污染。
- 私有集没有人工审核；只有机器参考回放与负控制测试。M1 人工门禁仍 open。
