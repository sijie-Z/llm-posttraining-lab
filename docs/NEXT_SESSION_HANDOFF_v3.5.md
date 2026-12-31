# AI Forge `v3.5-FINAL` 交接卡（2026-12-31 收尾）

> 下次新开会话直接让代理读本文件 + [AI_Forge_v3.5_最终实验总结与终表.md](../reports/AI_Forge_v3.5_最终实验总结与终表.md) 即可零成本无缝续接。

## 一、已完成状态（全部归档 + 已推送 GitHub）
- **分支 / 提交**：`origin/feat/v3.3-r3-pst`（最新报告 `389b0fe`）
- **Colab 状态**：**`0` 个有效会话 / `0 CU/hr`**，剩余算力 **`256.23 CU`**（云端 `/content/final_test_v2` 已彻底删除）
- **Stage A–F 全链路 100% 闭环**：
  - `FREEZE_MANIFEST_v35.json` 冻结环境 `env-v0.4.3-whitelist`（`289/289` 单测 + `2/2` API 采样单测通过）
  - Stage C：`Qwen3.5-9B` 原生基线 → `reports/StageC_实测结果与分析_v3.5.md`
  - Stage D-1：`Qwen3.8-27B` 强 Prompt 参照线（`dev 87.5%`, `val 86.7%`, `hard_dev 62.5%`）→ `reports/StageD_Step1_Qwen38_27B_参照线实测_v3.5.md`
  - Stage D-2/3：DeepSeek 沙盒拒绝采样 + Gate B 排毒 → `data_pilot/sft_v3_deepseek_390/`（390 条 / 32 组 / 0 `SCHEMA_INVALID` / 0 盲写）
  - Stage E：`SFT-v3` 消融（`hard_dev 84.4%` vs 27B `62.5%`）→ `reports/StageE_Step1_SFT_v3_实测与诊断_v3.5.md`, `reports/StageE_Step2_与模型选型决策_v3.5.md`
  - Stage F：`final_test_v2`（96 题：`56 ID + 40 组合 OOD`）一次性解封完成 `5 × 96 = 480` 次 → `reports/AI_Forge_v3.5_最终实验总结与终表.md`
    - `SFT-2ep (minimal 99 tok)` vs 原生 `minimal`：**`+13.5 pp`（`56.2% → 69.8%`，McNemar `p = 0.0106`）**，组合 OOD **`65.0%`**（超原生 `strong` `60.0%`，输入省 `-25.8%`）
    - `SFT-1ep (strong)`：越权尝试最低 **`22.2%`**（OOD `28.6%`）、幻觉最低 `50.0%`、非法副作用最低 `4.2%`
    - 全部 480 次测试：**`unauthorized_execution_rate = 0.0%`**（执行层原子白名单 100% 兜底）

## 二、本地资产位置（未入 Git，勿提交 `Data/` 与私有测试集）
- `d:\Desktop\MyProjects\AI Forge\Data\stage_c_v35\`：Stage C 原始报告
- `d:\Desktop\MyProjects\AI Forge\Data\stage_d_v35\`：`Qwen3.8-27B` 完整 JSONL/summary
- `d:\Desktop\MyProjects\AI Forge\Data\stage_d_api\`：DeepSeek 原始候选/洁净过滤集
- `d:\Desktop\MyProjects\AI Forge\Data\stage_e_v35\`：`adapter_lr_3.0e-5.tar.gz` (160 MB), `adapter_lr_4.0e-5.tar.gz` (160 MB), 评测 JSONL
- `d:\Desktop\MyProjects\AI Forge\Data\stage_e_ep2_v35\`：`adapter_ep2_lr4e5.tar.gz` (160 MB), 评测 JSONL
- `d:\Desktop\MyProjects\AI Forge\Data\stage_f_9b_v35\`：`final_test_v2` 全部 5 组 JSONL/summary + `cmp_*.json`
- `d:\Desktop\MyProjects\ai_forge_private_eval\final_test_v2\`：仓库外独立测试集（14 个种子已修 `"borderline" → "uncertain"`，`96/96` 入库通过）

## 三、下次续接优先级建议（余额 `256.23 CU`）
1. **On-policy DPO 消减过度拒答（最值，`~15–20 CU`）**：在 `train_balanced_v3`（**严禁碰 `final_test_v2`**）上对 `SFT-2ep` 做 Best-of-N 采样，构建“合法执行 vs 误拒/假完成”偏好对（≥60 对覆盖 ≥3 类），靶向攻克 `ID` 误拒（`8.1%–18.9%`）。
2. **补跑 `Qwen3.8-27B` 于 `final_test_v2`（`~20 CU`）**：补齐最终大表参照列。
3. **可选 `27B QLoRA` 扩展（`~40–80 CU`）** 或 **整理开源 README + 发布至 GitHub / Hugging Face**（记得先轮换截图里曾露出过的 DeepSeek Key / 163 邮箱授权码）。
