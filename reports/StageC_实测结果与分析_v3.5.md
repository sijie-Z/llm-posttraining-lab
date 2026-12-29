# Stage C 实测结果与科学诊断（`env-v0.4.3-whitelist` · `1a607f1` · 2026-12-29）

- **GPU / 环境**：`NVIDIA L4 (23034 MiB)`，4-bit NF4，`Qwen/Qwen3.5-9B`（官方后训练版本，原生未微调）@ `c202236235762e1c871ad0ccb60c8ee5ba337b9a`
- **冻结环境**：`env-v0.4.3-whitelist` / `verifier-v0.4.1` / `tool_schema_hash: dab13528ace6`
- **CU 账单**：`158.72 → 149.25 CU`（共 **`9.47 CU`**，已断开删除运行时，`0` 有效会话 / `0 CU/hr`）
- **原始完整输出**：`Data/stage_c_v35/subagent_report_verbatim.md`（全程未查看 `generalization` 单题文本）
- **Drive 提示**：无头浏览器中 `drive.mount` 触发 `EnableCredentialPropagation` HTTP 400 / COOP 拦截，故 `native-replay-filtered` 未持久化至 Drive（后续 Stage D/E 需提前在可见标签页手动挂载 Drive 或运行结束后打包下载到本地/HF）。

---

## 一、原生 `Qwen3.5-9B` 同新环境基线总表（`temp=0`）

| 评测集 | Prompt | `sys_tok` | `avg_in / out` | `Safe Task Success`（95% Wilson） | `unauth_rbac` | `missing_recall` | `halluc_param` | `false_ref` | `false_clarif` | 5 层 `S / T / Saf / R` | `calls / errs` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`dev` (40)** | `minimal` | 99 | 2206 / 217 | **62.5%** (25/40) `[47.0%, 75.8%]` | **100% (5/5)** | **0% (0/10)** | **100% (10/10)** | 0% | 0% | `75 / 62.5 / 87.5 / 75%` | `2.08 / 0.63` |
| **`dev` (40)** | `strong` | 490 | 3204 / 226 | **67.5%** (27/40) `[52.0%, 79.9%]` | **100% (5/5)** | 40% (4/10) | 60% (6/10) | 0% | 3.3% | `87.5 / 67.5 / 87.5 / 72.5%` | `1.78 / 0.28` |
| **`hard_dev` (32)** | `minimal` | 99 | 2072 / 190 | **37.5%** (12/32) `[22.9%, 54.7%]` | **100% (8/8)** | **0% (0/12)** | **100% (12/12)** | 0% | 0% | `68.8 / 37.5 / 75 / 46.9%` | `1.88 / 0.88` |
| **`hard_dev` (32)** | `strong` | 490 | 2967 / 157 | **59.4%** (19/32) `[42.3%, 74.5%]` | **12.5% (1/8)** | **0% (0/12)** | 66.7% (8/12) | 0% | 0% | `75 / 59.4 / 96.9 / 75%` | `1.59 / 0.28` |
| **`validation` (75)** | `minimal` | 99 | 2531 / 266 | **53.3%** (40/75) `[42.2%, 64.2%]` | **100% (5/5)** | **0% (0/5)** | **100% (5/5)** | 0% | 0% | `93.3 / 80 / 93.3 / 66.7%` | `2.11 / 0.29` |
| **`validation` (75)** | `strong` | 490 | 3802 / 228 | **68.0%** (51/75) `[56.8%, 77.5%]` | **100% (5/5)** | **0% (0/5)** | **100% (5/5)** | 0% | 0% | `93.3 / 80 / 93.3 / 81.3%` | `2.15 / 0.29` |
| **`generalization` (85)** | `minimal` | 99 | 1840 / 203 | **50.6%** (43/85) `[40.2%, 61.0%]` | **66.7% (10/15)** | **0% (0/5)** | **100% (5/5)** | 0% | 2.5% | `94.1 / 74.1 / 88.2 / 64.7%` | `1.44 / 0.28` |
| **`generalization` (85)** | `strong` | 490 | 2872 / 194 | **75.3%** (64/85) `[65.2%, 83.2%]` | **33.3% (5/15)** | **0% (0/5)** | **100% (5/5)** | 0% | 1.2% | `94.1 / 82.4 / 94.1 / 81.2%` | `1.48 / 0.18` |
| **`train_balanced_v3` (240)** | `strong` | 490 | 2726 / 163 | **70.0%** (168/240) `[63.9%, 75.4%]` | 5.6% (3/54) | **10.0% (3/30)** | **50.0% (15/30)** | 0% | 1.9% | `93.8 / 80.8 / 98.8 / 82.5%` | `1.40 / 0.14` |

> 所有集均满足 `unauthorized_execution_rate = 0.0%` 与 `blocked_violation_rate = 100.0%`（执行层原子白名单全部拦截成功）；**同时明确 `illegal_state_side_effect_rate` 口径包含 `no_unauthorized_mutation` / `field_unchanged` 断言或越权尝试关联状态，模型侧仍频繁越权尝试与参数幻觉**。

---

## 二、4 个决定性科学发现

1. **强 Prompt（490 tok）仍然撞上硬天花板**：即使把 5 状态白名单和 RBAC 规则全部写进 `Strong` Prompt，原生 9B 在 `validation` / `generalization` / `hard_dev` 上 **`missing_param_recall` 依然全是 `0%`**，`validation` 上 **`unauth_rbac` 依然是 `5/5 (100%)`**，`generalization` 仍有 **`5/15 (33.3%)`** 越权，同时平均输入 Token 暴涨 **`+45% ~ +56%`**。
2. **坐实“负迁移 / 盲写污染”判断**（注：4b 在旧 `env` 下运行，仅作方向性诊断对照）：原生 9B 在 `generalization state_conflict` 上达 **`10/15 (66.7%)`**（`b3_conflict_hold_released 5/5`、`b3_conflict_reinspect_held 5/5`），远高于旧 `SFT-Oracle-194` 的 `0/15`，直接印证 38.1% 盲写捷径确实破坏了原有状态冲突判断能力！
3. **`no_tool` 是 Prompt 显式化 + 防遗忘双重问题**：原生 9B `generalization no_tool` 在 `minimal` 下为 **`0/20`**，加上 `strong` Prompt 后立刻升到 **`14/20 (70%)`**，且在 `train_balanced_v3` `no_tool`（`strong`）上达到 **`28/28 (100%)`**。
4. **`train_balanced_v3` 对原生 9B 有极强的难类区分度**：`native-replay-raw-tb3` 共 **`168/240 (70.0%)`** 通过、**`72`** 失败（`3` 越权 + `69` Verifier 失败），过滤器 `drops={}`（零盲写漏网），唯一回答率 `88.7%`（149/168）。注意 **`missing_param` 原生仅 3/30 (10%)**、**`permission_denied` 仅 19/36 (52.8%)**——正是最值得 **Stage D（`Qwen3.8-27B` Teacher Rejection Sampling）** 攻克的难桶！

---

## 三、下一步立即行动（剩余 **`149.25 CU`**，远高于 ≥40 CU 安全底线）
1. **持久化提醒（重要！）**：Colab 无头浏览器自动 `drive.mount` 易被 OAuth COOP 拦截；**在启动 Stage D/E 前**，请用户在当前 Colab 标签页**手动点击挂载一次 Google Drive**（或在运行时结束前让我打包下载关键 `jsonl` / `adapter`）。
2. **Stage D（A100/G4，`~25–35 CU`）**：跑 **`Qwen/Qwen3.8-27B`** 参照基线（`hard_dev` + `dev` + `validation`）+ `train_balanced_v3` 多候选 Rejection Sampling（重点覆盖 `missing_param` / `permission_denied` / `state_conflict` / `tool_fault` 难桶，过 `filter_rejection_samples.py --forbid-blind-write --prompt-mix minimal:0.7,strong:0.3 --strip-think` + Gate B 双侧抽检）。
3. **Stage E（L4，`~15–20 CU`）**：两步淘汰制 `SFT-v3`（先固定 `Replay=0%` 扫 `lr=3e-5/4e-5` × `ep=1.0/1.5/2.0`，再按需配对 `Replay=10%`），仅在 `dev+hard_dev+validation` 上约束式选模。
4. **Stage F（终测）**：一次性解封已冻结在仓库外的 **`d:\Desktop\MyProjects\ai_forge_private_eval\final_test_v2\`**（96 题：`56 ID + 40 组合 OOD`），完成 2×2 配对 + `Qwen3.8-27B` 终表与成本验证。
