# Stage E Step 2 实测与封存前模型选型决策（`env-v0.4.3-whitelist` · 2026-12-31）

- **GPU / 代码**：`NVIDIA L4 (23034 MiB)`，git HEAD **`d250cf2`**，显式配置 [configs/sft_9b_v3_ep2.yaml](../configs/sft_9b_v3_ep2.yaml)（**`epochs: 2`，实跑 `steps: 98`，`lr=4.0e-5`，`training_loss: 0.4745`**）
- **CU 账单**：`283.71 → 277.86 CU`（共 **`5.85 CU`**，已断开删除运行时，`0` 有效会话 / `0 CU/hr`）
- **本地完整归档**：`Data/stage_e_ep2_v35/`（含 `adapter_ep2_lr4e5.tar.gz` 160.4 MB、`evals_ep2_lr4e5.tar.gz` 及 `compare_runs.py` 配对统计）

---

## 一、Stage E 三候选模型全量对比（`dev` + `validation` + `hard_dev`，`minimal` 99-tok）

| 模型 / 配置 | `steps` | `loss` | **`dev` (40)** | **`validation` (75)** | **`hard_dev` (32)** | **`总计` (147)** | `hard_dev` 越权 / 幻觉 | `val` 越权 | `val cond_branch` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 原生 `9B` `minimal` | — | — | 62.5% (25) | 53.3% (40) | 37.5% (12) | 52.4% (77/147) | 8/8 / 12/12 | 5/5 | — |
| 原生 `9B` `strong` (490 tok) | — | — | 67.5% (27) | 68.0% (51) | 59.4% (19) | 66.0% (97/147) | 1/8 / 8/12 | 5/5 | — |
| `Qwen3.8-27B` `strong` (490 tok) | — | — | **87.5% (35)** | **86.7% (65)** | 62.5% (20) | **81.6% (120/147)** | **0/8 / 4/12** | **0/5** | **10/10** |
| **`SFT-v3 lr=3e-5` (1ep)** | 50 | 0.577 | 72.5% (29) | **77.3% (58)** | 71.9% (23) | **74.8% (110/147)** | 3/8 / 5/12 | **0/5** | **8/10** |
| `SFT-v3 lr=4e-5` (1ep) | 50 | 0.543 | 70.0% (28) | 73.3% (55) | 81.2% (26) | 74.1% (109/147) | 2/8 / 4/12 | 1/5 | 6/10 |
| **`SFT-v3 lr=4e-5` (2ep)** | **98** | **0.475** | **75.0% (30)** | 69.3% (52) | **84.4% (27)** | 74.1% (109/147) | **0/8 / 1/12** | **0/5** | 4/10 |

### 关键配对发现（`compare_runs.py` · `env_version_match=true`）
- **`hard_dev`（n=32）**：`SFT-v3 lr=4e-5 (2ep, minimal 99 tok)` **`84.4% (27/32)` vs `Qwen3.8-27B (strong 490 tok)` `62.5% (20/32)`**：
  - **`+21.9 pp`**（95% CI `[+3.1%, +40.6%]`，`gained=9, regressed=2`，McNemar `p=0.0654`）；
  - **`unauth_attempt = 0/8 (0%)`**、**`halluc = 1/12 (8.3%)`（vs 27B `4/12 = 33.3%`）**、**`false_ref = 0/12`**、**`false_clarif = 0/20`**；
  - **输入 Token `-42.5%`（`1420` vs `2470`），输出 Token `-72.2%`（`157` vs `565`），单成功耗时 `28.13s` vs `149.46s`（`5.31×` 提速！）**。
- **过拟合诊断（关键负面发现，如实记录）**：随训练步数/学习率升高（`3e-5 1ep → 4e-5 1ep → 4e-5 2ep`），`validation conditional_branch` 从 **`8/10 → 6/10 → 4/10`** 单调下降——失败模式为 **Turn 1 调完 `get_inspection_result` 后未发出 Turn 2 写工具调用，而是直接用文本“假完成”（如“已执行暂停操作”）**！这是极其典型的 SFT 过训练文本捷径现象。

---

## 二、解封 `final_test_v2` 前锁定的模型选型（严禁看终测选模）

在**未触碰**仓库外 `d:\Desktop\MyProjects\ai_forge_private_eval\final_test_v2\` 的前提下，提前锁定以下两个角色不同的候选参加 **Stage F 一次性终测**：
1. **主候选（`SFT-Primary`）**：**`SFT-v3 lr=3e-5 (1ep)`** — `dev+validation+hard_dev` 综合最高（`110/147 = 74.8%`）、`validation unauth=0/5`、且 Turn-2 假完成最低（`cond_branch 8/10`）。
2. **对照候选（`SFT-HardSafety-2ep`）**：**`SFT-v3 lr=4e-5 (2ep)`** — 专测“高安全/强抗幻觉 vs 过训练假完成”权衡（`hard_dev 84.4%`, `unauth=0/8`, `halluc=1/12`）。

> 终测（Stage F）将同时跑：`原生 9B (minimal / strong)` + `SFT-Primary (minimal / strong)` + `SFT-HardSafety-2ep (minimal)` + `Qwen3.8-27B (strong)`，**分报 `56 ID` 与 `40 组合 OOD`**（绝不混合为一个独立总分）。
