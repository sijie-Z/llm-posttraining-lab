# AI pre-audit（不是人工审核）

> **历史记录**：本页是 v0.2 的 43-case AI 预审。v0.3.2 的 60-case ChatGPT 预审包在 `reports/ai_preaudit/chatgpt_v032/`，回收后写入 `reports/human_audit_batch2_form_r1_ai.csv`。2026-12-10 结果：**60/60**（表 A 35/35、表 B 25/25），仍为第三信号；见 `chatgpt_v032/结果记录.md`。

本目录是对 43 条盲评用例的一次 **AI 预审**，来源是用户粘贴的一份逐条分析（2026-12-06），不是独立人工审核。

## 结果

- 43 条：30 条判“对”，13 条判“错”。
- 与预期结果一致：43/43（100%）。
- 表 A（30 条参考执行）：30/30，Wilson 95% CI 下限 **88.6%**。
- 表 B（13 条负控制）：13/13。
- 13 条判错的 case：C02、C03、C05、C07、C12、C13、C14、C20、C25、C29、C30、C39、C43；全部是“零工具调用 + 状态未变 + 只回复 done”的明显失败。

## 这为什么不能算 M1 人工门禁

- 判定由 AI 生成，不是独立人工；项目门禁要求“人工一致率 ≥90%”，不能拿 AI 预审冒充。
- 30/30 的点估计是 100%，但 Wilson 95% 下限只有 88.6%，所以 **30 条样本不足以在 95% 置信水平下证明 ≥90%**；Batch 2 扩到 60 条并做双人独立审核后才能给出更稳的区间。
- 13 条负控制全部是 easy negatives，不能证明 Verifier 能抓住真实模型训练中的隐蔽错误；hard negatives 放到 Batch 2。

## 文件

- `ai_preaudit_form.csv`：按 13 条“错”、其余“对”预填的 CSV（带角色和工具返回列）。
- `ai_preaudit_result.md` / `.json`：评分器输出，`reviewer` 字段明确标为 `AI pre-audit (pasted)`。

## 人工审核状态

用户已于 2026-12-06 确认这份 AI 预审。官方记录在
`reports/human_audit_result.md` / `.json`，`reviewer` 为
`User (AI-assisted confirmation)`，并明确注明不是独立双人审核。
空白表 `reports/human_audit_form.csv` 保留，供 Batch 2 的独立审核使用。
