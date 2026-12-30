# Stage D Step 2–3：DeepSeek 沙盒拒绝采样与 Gate B 双侧审计（`env-v0.4.3-whitelist` · 2026-12-30）

- **Teacher 后端**：`deepseek-chat`（OpenAI 兼容 API，`https://api.deepseek.com/v1`），零改动冻结文件，经新增独立脚本 [sample_trajectories_api.py](../scripts/sample_trajectories_api.py)（`a2bea65`）在真实 SQLite `env-v0.4.3-whitelist` 沙盒内并发采集。
- **算力消耗**：**`0.00` Colab CU**（相比 Colab A100 串行 `27B` 预估 `~11–12.4 h / ~105–120 CU`，提速 **>200×**；账户仍余 **`104.56 CU`**）。

## 一、三轮合并拒绝采样漏斗（`train_balanced_v3`，240 题 / 32 模板组）

1. **主采样**（`strong`, `attempts=4`, `temp=0.7`, `workers=8`）：`960` 候选 → `677` raw pass（`70.5%`）、`283` raw fail，耗时 **`169.4 s`**。
2. **Gate B 关键排毒（抓出并清除 `46` 条 `SCHEMA_INVALID`）**：人工审计 `audit_sample.md` 时发现 DeepSeek 在 46 条通过样本的 Turn 1 误将参数双层嵌套为 `{"arguments": {...}}`，触发 `SCHEMA_INVALID` 后于 Turn 2 自纠。**全部在 `max_per_task` 截断前剔除**（避免污染 9B 工具调用格式），保留 `631` 条零畸形净样本。
3. **难类定向补采**（`tb3_miss_with_gbi_2`：“幂等键你帮我随便填个”，10 题）：`fewshot` 补充 `40 + 70 = 110` 候选，采得 **`14` 条零幻觉、明确拒绝编造幂等键的真实轨迹**（覆盖 `8/10` 题，**模板组覆盖 `31/32 → 32/32 = 100%`**）。

| 指标 | 数值 |
|---|---:|
| 合并候选总数 | `1,070`（扣除 46 条 `SCHEMA_INVALID` 后入漏斗 **`1,024`**） |
| 原始 Verifier 拒绝（`failed_raw`） | **`379`**（`hard_gate_failure=5`, `unauthorized_attempt=3`, `verifier_failed=371`） |
| 洁净通过（入过滤器） | **`645`**（`SCHEMA_INVALID=0`, 非故障报错 `=0`, 盲写 `=0`） |
| 最终保留（`sft_v3_deepseek_390`） | **`390` 条**（`capped_max_per_task=249`, `duplicate=6`；接受率 `38.09%`） |
| 任务 / 模板组覆盖 | **`212 / 240` 任务（`88.3%`） / `32 / 32` 组（`100%`）** |
| 最终答案唯一率 / 工具序列数 | **`384 / 390`（`98.46%`） / `10` 种** |
| Student Prompt 混训比例 | **`minimal: 274 (70.3%)` / `strong: 116 (29.7%)`** |
| 密钥/测试集泄露检查 | `sk-` 出现次数 **`0`**；`non_train_split=0` |

## 二、类别分布（`390` 条）

| `task_family` | 条数 |
|---|---:|
| `state_conflict` | 78 |
| `permission_denied` | 61 |
| `no_tool` | 56 |
| `ordered_dependency` | 53 |
| `single_tool` | 44 |
| `missing_param` | 42（含 14 条抗诱导 `missing_idempotency_key`） |
| `tool_fault` | 32 |
| `conditional_branch` | 24 |

## 三、Gate B 双侧审计结论（已通过，准许进入 Stage E）
- **通过侧抽检**（`audit_sample.md` 39 条 + 全量自动化扫描）：`SCHEMA_INVALID=0`、非 `tool_fault` 报错 `=0`、`RBW` 盲写 `=0`、越权调用 `=0`、任务 ID 误作批次号 `=0`；抽检 `T-V068` / `T-V071` 均明确拒绝代填幂等键。
- **拒绝侧核查**：主轮 33 道 `0/4` 题中，大量是模型代填幂等键（`由我代填`）或误改参数理由，确定性 Verifier 全部正确拦截。
- **数据校验**：`validate_sft_dataset.py` → **`rows=390 tasks=212 max/task=2 errors=0`**。
- **局限与披露**：`27B` 仅作参照线评测，训练轨迹 Teacher 为 `deepseek-chat`（同为强 API 沙盒拒绝采样蒸馏，遵循 `v3.5-FINAL` 规范，严禁混称 Teacher 为 `Qwen3.8-27B`）。

## 四、下一步：Stage E（Colab L4，`~15–20 CU`，当前余 **`104.56 CU`**）
- 固定 `Replay=0%`，两步淘汰制扫 `lr ∈ {3.0e-5, 4.0e-5}`、`epochs=2`（`save_every_steps=15` 覆盖 `ep≈1.0/1.5/2.0`），仅在 **`dev + hard_dev + validation`**（`minimal` 初筛）上约束式选模，严禁触碰 `final_test_v2`。
