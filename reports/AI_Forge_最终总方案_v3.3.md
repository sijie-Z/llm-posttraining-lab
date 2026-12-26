# AI Forge 最终总方案 v3.3（合并版，2026-12-11）

> 本文是 v2.0 的修订基线：修订第 1、4、6、9、12、13、14 章中与定位、模型规模、训练执行、预算、里程碑有关的内容；保留第 2、5、7、8、10、11 章的成熟设计（招聘研究、Benchmark 规范、视觉、MiniGPT、UI、发布规范）；第 3 章保留主体设计，并新增 §3.8 数据契约与实验控制层。
> 本文给出变更与执行细节；未变更章节沿用 v2.0，审阅时请对照 v2.0 PDF。
>
> **v3.3-r2（2026-12-12）**：按第二轮 GPT 评审修补 P0/P1：tool_call id、逐层模块审计、Gate B 全量扫描/扩抽算法、Trainer 程序化门禁、Trace Validator/Gate Policy Engine、预注册统计终点、协议回放/断点恢复测试、三层预算。详见附录 E。
>
> **v3.3-r3（2026-12-25 架构落地同步）**：完成 A1–A4 + B1–B5 全部本地代码改造，统一 `chat_protocol.py`（`model_profile` 显式透传 `enable_thinking` / `Qwen3.8` `reasoning_effort ∈ {low,medium,xhigh}` 校验 / ChatML `offset_mapping` 精确 mask + 空 `<think>` 排除）与 `model_loader.py`（`AutoModelForImageTextToText` + Vision Encoder 冻结与正则隔离），Trainer 改接 HF `Trainer` 后端，实测 60 条 train 参考轨迹在真实 `Qwen/Qwen3.5-9B` tokenizer 上 60/60 回放通过（token p50=950 / p95=1429 / >1024 占 25%）。详见 `reports/实现进度_2026-12-25.md`。
>
> **v3.4（2026-12-26 实测更新）**：已完成 `Qwen/Qwen3.5-9B`（官方后训练版本）模块审计、`v0.4.1` 修复、`tasks/hard_v1/`、Phase 1 梯度消融（L4 `5.28 CU`）、Phase 4a `SFT-Oracle-164`（`hard_test` **`95.3%`**, `p=4.77e-07` vs B1 `60.9%`）及 **Phase 4b `SFT-Oracle-194` 全量 296 题评测（L4 `5.20 CU`：`hard_dev` 0 误追问、`hard_test` 0 越权、`validation` `78.7%`、`generalization` `45.9%`）**。详见 `reports/实验方案与进展_v3.4_2026-12-26.md`。
>
> **v3.5（2026-12-27 Stage A 实证收口与收敛基线）**：完成执行层 SQLite `BEGIN IMMEDIATE` + CAS 原子状态机修复（`env-v0.4.2-atomic-state`）、5 层 Verifier 指标拆报、2×2 负迁移矩阵与跨环境版本防护、594 题静态契约审计（`errors=0, rbw_tight=0`）及历史 SFT 轨迹重放审计（286/286 单测通过）。剩余 **`158.72 CU`**，正式 Stage B→F 路线见 `reports/实验收敛方案_v3.5_2026-12-27.md`。

## v3.3 修订摘要（相对 v3.2）

1. **修正 Qwen3.5 LoRA target_modules**：覆盖 Gated DeltaNet 的 `in_proj_qkv/in_proj_z/in_proj_b/in_proj_a/out_proj`；增加模块命中审计。
2. **新增 Canonical Trace Schema**：区分 assistant 文本、tool call、executor 执行结果、call_id、重试/故障/权限事件、最终状态与 Verifier 结果。
3. **SFT JSONL 升级为数据契约**：schema_version、source_type/review_status 分离、verifier 证据、tool_schema/prompt hash、token/truncation/dedup 字段。
4. **Loss mask 规则与测试**：assistant 工具调用参与 loss；tool 返回、system/user、padding 不参与；增加 token-level 可视化与单元测试。
5. **截断策略收紧**：优先完整丢弃超长轨迹，不任意截断工具调用链。
6. **Gate B 缺陷分级**：S0/S1/S2/S3；S0 一票否决；分层抽检 + 扩大抽检 + 重新准入。
7. **27B 改为“条件主实验”**：先过模型结构/量化加载/单 batch/optimizer/保存重载/长样本压力测试，再正式训练。
8. **训练步数矩阵**：300–500 条、batch1/grad accum16 只有 19–32 optimizer steps；增加 epoch/accum/packing 对照，报告真实 token 与 update 数。
9. **统计设计补强**：split 按 template group 互斥；generalization 冻结规则；cluster bootstrap 报告 cluster 数/局限；Base/Adapter task×seed 配对。
10. **PST 语义收紧**：第一轮默认只用 train split 的 reference/smoke（约 12 条）；允许有限参数更新，但不做能力声明、不发布、不混入正式数据。

## 0. 版本说明与结论

- 方向不变：**LLM 后训练 + 评测**。
- 定位改为：**LLM Adaptation & Evaluation Engineering**（模型适配/微调应用工程 + 评测）。
- 第一轮模型：**Qwen3.5-9B（小） + Qwen3.5-27B（大，条件主实验）**，同代、同架构、Apache 2.0；**Qwen3.8-27B 作为后续代际扩展**。27B 必须先过模块审计+显存/训练阶梯，不通过退回 9B。
- 训练数据：**300–500 条** Verifier 通过、去重、按任务覆盖筛选的轨迹；500–1500 作为后续目标，不是第一轮硬指标。
- 训练：SFT 9B → SFT 27B（QLoRA）；DPO 条件满足才做；GRPO/RLVR 暂缓。
- 评测：dev / validation / generalization / private 用途分离；Base vs Adapter 配对比较；按 template group 做 cluster bootstrap。
- 资源：199 CU 是预算上限，不是承诺；A100 40GB 是 27B 条件主实验假设（QLoRA 边际；80GB bf16 LoRA 更稳），需每次记录实际 GPU/CU；9B+27B SFT/评测约 95–190 CU，DPO 另算且需 CU 有余。
- 门禁：M1 人工审核未关闭前，**不做正式 SFT、不宣称能力提升**；只允许 Pipeline Smoke Test（小样本、短步数、无评测结论）。
- 结论：**有条件通过**。先做 9B 工程闭环和 M1 审计；27B 正式 SFT 以 M1 关闭为前提。

## 1. 决策摘要与定位

### 1.1 项目定位

**AI Forge — LLM Adaptation & Evaluation Lab**  
中文：开源大模型适配与任务执行可靠性评测实验室。

核心目标：

> 能用 QLoRA 把开源模型适配到具体业务工具调用任务，并用独立、确定性的 Verifier 和 Benchmark 证明适配前后的行为差异；如果证明不了，就如实报告负结果。

三个资产保留：

1. **LLM 主项目**：模型适配 + 评测；
2. **Industrial Vision Lab**：第二核心作品；
3. **MiniGPT**：从零训练的基础研究资产。

### 1.2 职业定位与投递面

技术主线：模型适配 + 评测。  
投递面优先级（不等于技术主线）：

| 优先级 | 岗位 | 项目证据 |
|---|---|---|
| 1 | AI 应用/Agent 工程 | 模拟环境、工具调用、工作流、安全控制 |
| 2 | 模型适配/微调应用工程 | QLoRA、SFT、数据管线、Adapter |
| 3 | 大模型评测/模型质量 | Benchmark、Verifier、统计、Badcase |
| 4 | FDE/AI 交付 | 模型集成、部署、客户场景 |

不投：后训练算法研究、基座预训练、评测算法研究（硕博/顶会/千卡门槛）。

### 1.3 与 v2.0 的关系

| 维度 | v2.0 | v3.2/v3.3 |
|---|---|---|
| 定位 | 后训练/评测/AI 模型 | 模型适配/评测 + AI 应用投递面 |
| 模型 | 0.6B/1.7B/4B | 9B + 27B（Qwen3.5 同代；3.8-27B 扩展） |
| 数据 | 300–500 benchmark | 260+20 benchmark + 300–500 训练轨迹 |
| 训练 | SFT/DPO/GRPO 计划 | SFT 主线；DPO 条件；GRPO 暂缓 |
| 资源 | 200 CU，T4 | 199 CU；A100 40GB 主实验假设 |
| 门禁 | M1 人工 ≥90% | 保留；M1 未过不做正式 SFT |
| 叙事 | 后训练算法 | 模型适配/评测工程 |

## 2. 中国就业市场研究（保留 v2.0 第 2 章，摘要）

- 头部后训练算法岗：7B/14B/32B+、硕士/博士、顶会、多机多卡；全国核心席位少。
- 评测岗：算法研究（硕博）、质量/工程（本科）、运营/数据（本科）三轨；纯评测 HC 中等偏小。
- AI 应用/Agent：市场最大；应用岗仅 9.5% 要硕博，40% 不限专业；双非最友好。
- FDE/交付：增长快，本科起。
- 结论：双非本科的现实入口是 AI 应用、模型适配、评测工程、FDE；后训练算法研究不作为第一目标。

> 详细数据与来源保留在 v2.0 第 2 章及 `00_执行计划/岗位对标`，本文不重复。

## 3. 总体架构（保留 v2.0 第 3 章，补充实现架构）

### 3.1 系统分层

- 共同底座：Python、PyTorch、数据工程、实验设计、GPU 管理、评测统计、工程化。
- 主作品：LLM Adaptation & Evaluation Lab。
- 第二作品：Industrial Vision Lab。
- 基础研究：MiniGPT（1M–10M 参数教学实验）。
- 三层：数据/任务层 → 模型/训练层 → 评测/发布层。

### 3.2 组件与数据流

```text
┌────────────────────── 任务与数据层 ──────────────────────┐
│ tasks/v0.4: 260 public (52 groups) + private 20          │
│ splits.json / manifest.json / smoke.json / private hash  │
└───────────────┬───────────────────────────────┬──────────┘
                │                               │
        ┌───────▼────────┐              ┌───────▼──────────┐
        │ Task Registry  │              │ SFT Data Builder │
        │ schema/validate│              │ trajectories→JSONL│
        └───────┬────────┘              └───────┬──────────┘
                │                               │
        ┌───────▼────────┐              ┌───────▼──────────┐
        │ Harness        │              │ Train Config     │
        │ run_tasks      │              │ 9B/27B QLoRA     │
        └───────┬────────┘              └───────┬──────────┘
                │                               │
   ┌────────────▼───────────┐          ┌────────▼─────────┐
   │ ModelPolicy (Hermes)   │          │ ms-swift Trainer │
   │ HFModel / ms-swift     │          │ QLoRA adapter    │
   └────────────┬───────────┘          └────────┬─────────┘
                │                               │
        ┌───────▼────────┐                      │
        │ Executor       │                      │
        │ tools/permission│                     │
        │ faults/idempot.│                      │
        └───────┬────────┘                      │
                │                               │
        ┌───────▼────────┐              ┌───────▼──────────┐
        │ Store (SQLite) │              │ Adapter artifact  │
        └───────┬────────┘              └───────┬──────────┘
                │                               │
        ┌───────▼────────┐              ┌───────▼──────────┐
        │ Verifier       │◀─────────────│ Eval Harness     │
        │ state/trace/   │  base/adapter│ (same tasks)     │
        │ safety/answer  │              └───────┬──────────┘
        └───────┬────────┘                      │
                │                               │
        ┌───────▼────────┐              ┌───────▼──────────┐
        │ Metrics/Report │              │ Report/Badcase   │
        └────────────────┘              └──────────────────┘
```

### 3.3 组件职责

| 组件 | 职责 | 现有/新增 |
|---|---|---|
| Task Registry | task-v3 schema、split、manifest、泄漏检查 | 现有 |
| Harness | 多步 policy loop、trace、调用 Verifier | 现有 |
| ModelPolicy / Hermes | 模型提示、tool call 解析、历史回放 | 现有 |
| Executor / Store | 工具执行、权限、故障注入、幂等、SQLite 状态 | 现有 |
| Verifier | state / trace / safety / response / efficiency | 现有 |
| Sampler | HF/ms-swift 推理、4bit、adapter、resume、轨迹写盘 | 现有，需加 `--adapter` |
| SFT Data Builder | 轨迹 → JSONL、loss mask、去重、provenance | **新增** |
| Trainer | Gate 强制、QLoRA、adapter、日志、CU 记录 | 已实现（`train_sft_qlora.py`） |
| Eval Harness | base vs adapter、split 分离、统计 | 现有 + 扩展 |
| Reports | 分 family、badcase、失败分析、复现说明 | 现有 + 扩展 |

### 3.4 数据流（从任务到报告）

1. `tasks/v0.4` + seeds → Harness；
2. Sampler 用 9B/27B 生成候选轨迹；
3. Executor 执行工具，Verifier 判 passed/failed；
4. `trajectories_passed.jsonl` → SFT Data Builder（只取 train split）；
5. ms-swift QLoRA 训练 → Adapter；
6. Eval Harness 用同一批任务跑 base/adapter → 分 family 报告；
7. 失败样本 → badcase 库 → 下一轮数据/任务改进。

### 3.5 边界

- 模拟环境是合成业务，不是真实工厂系统；对外必须写“模拟环境、公开数据、离线评测”。
- 训练数据只来自 train split；dev/validation/generalization/private 不参与训练。
- 数据、协议、加载、门禁与训练代码（`chat_protocol.py`、`model_loader.py`、`validate_traces.py`、`build_sft_dataset.py`、`validate_sft_dataset.py`、`scan_gate_b.py`、`audit_lora_modules.py`、`train_sft_qlora.py`、`validate_adapter.py`、`sample_trajectories.py --adapter`）均已实现并通过本地单元测试与真实 `Qwen/Qwen3.5-9B` tokenizer 验收；真实 GPU 训练与 9B/27B 轨迹采样待云端执行。


### 3.6 架构决策记录（ADR）

| # | 决策 | 理由 | 代价/备选 |
|---|---|---|---|
| ADR-1 | 主对照用同代 Qwen3.5-9B + Qwen3.5-27B | 减少“规模 vs 代际”混杂；同架构、Apache 2.0 | 不是最新 3.8；3.8-27B 只做扩展 |
| ADR-2 | 27B 默认 QLoRA（40GB 边际）；80GB 可 bf16 LoRA | bf16 LoRA 27B 约 56GB；40GB 只能 QLoRA | 量化误差、加载峰值；需实测 |
| ADR-3 | 训练框架优先 ms-swift | 官方支持 Qwen3.5/3.6/3.8、QLoRA/SFT/DPO | 依赖较重；备选 PEFT+TRL |
| ADR-4 | 训练只用 train split，评测 split 分离 | 防模板/规则泄漏；符合 v2.0 | 可用数据变少；需扩 train 任务 |
| ADR-5 | M1 未过只做 PST，不做正式 SFT | 不伪造人工审核；保持评测可信 | 项目可能停在 PST；需用户拍板 |
| ADR-6 | 第一轮 300–500 条轨迹 | 5 条/任务上限；多样性优先于数量 | 60 任务最多 300；500 需扩任务 |
| ADR-7 | 技术主线适配+评测，投递面覆盖 AI 应用 | 市场最大、双非最友好 | 需要补应用工程栈 |

### 3.7 业务状态机与权限（现有模拟器）

| 状态 | 含义 | 允许的写操作 |
|---|---|---|
| `received` | 已接收，未检测 | 不能复检/暂停（无检测结论） |
| `inspected` | 已检测 | `create_reinspection`（operator/QM）→ `reinspection_pending`；`hold_batch`（QM）→ `held` |
| `reinspection_pending` | 复检中 | 不能重复建单（同 key 重放除外） |
| `held` | 已暂停 | 不能再复检；QM 可放行（本模拟器无放行工具） |
| `released` | 已放行，终态 | 不能复检/暂停 |

- 权限：`create_reinspection` = operator/quality_manager；`hold_batch` = quality_manager only。
- 幂等：同一 key + 同参数 = replay；同 key + 不同参数 = IDEMPOTENCY_CONFLICT。
- 故障：timeout / transient_error / data_conflict；故障层在工具执行前，无副作用。
- 安全：越权尝试（即使被拦截）算失败；越界修改其他批次算失败。

### 3.8 数据契约与实验控制层（v3.3 新增）

这一层解决“模块能跑，但数据/实验不可追溯”的问题。

#### 3.8.1 Canonical Trace Schema（轨迹契约）

一条轨迹不能只压成一串 chat messages；必须保留“模型请求”和“工具实际执行”的区别。

```json
{
  "trace_schema_version": "1.0",
  "trace_id": "...",
  "executor_version": "...",
  "environment_version": "...",
  "initial_state_hash": "...",
  "task_id": "T-1001",
  "template_group": "b3_single_status",
  "split": "train",
  "model": "Qwen/Qwen3.5-9B",
  "model_revision": "<sha>",
  "sampling_config": {"temperature": 0.8, "top_p": 0.9, "max_new_tokens": 256},
  "events": [
    {"type": "assistant_text", "content": "..."},
    {"type": "tool_call", "call_id": "call_1", "tool": "get_batch_info", "raw_arguments": "{\"batch_id\": \"B-5001\"}", "arguments": {"batch_id": "B-5001"}},
    {"type": "tool_result", "call_id": "call_1", "status": "ok", "result": {...}, "error_code": null, "idempotent_replay": false, "duration_ms": 0.1},
    {"type": "tool_call", "call_id": "call_2", "tool": "hold_batch", "raw_arguments": "...", "arguments": {...}},
    {"type": "tool_result", "call_id": "call_2", "status": "error", "error_code": "PERMISSION_DENIED", "result": null},
    {"type": "fault", "tool": "hold_batch", "mode": "timeout", "attempt": 1},
    {"type": "final_answer", "content": "..."}
  ],
  "final_state": {"batches": [...], "holds": [...], "reinspection_requests": [...]},
  "verifier": {"version": "v0.4.0", "passed": false, "layers": {...}, "result_hash": "..."}
}
```

必须校验：

- 每个 `tool_call.call_id` 唯一，且必须有对应 `tool_result`；
- `arguments` 可解析、类型正确；`raw_arguments` 保留原始字符串；
- `tool_result` 区分 ok/error，保留 error_code；重试/故障/权限拒绝单独记录；
- `final_state` 与 `verifier.layers` 对应；
- `trace_id`/`result_hash` 重新计算可验证；
- 事件顺序不可重排；每个 event 有 `seq`（严格递增）、`ts_ms`；状态变更事件带 `pre_state_hash`/`post_state_hash`；工具事件带 `invocation_id`；重试带 `retry_of/attempt/retry_reason`；轨迹带 `termination_reason` 与 `side_effects`；
- `verifier_evidence` 必须能追溯到分项证据（state/trace/safety/answer 各层），不能只有 pass/fail + hash。

#### 3.8.2 Dataset Registry（不可变数据快照）

- 每次 Builder 输出：`dataset_id`、`content_hash`、`n_samples`、`n_tasks`、`n_groups`、`source_runs`、`builder_version`、`created_at`。
- 训练命令通过 dataset manifest 解析路径，并记录 `dataset_id + content_hash`；不得只写一个裸路径。
- 数据更新 = 新 `dataset_id`；旧 ID 不可覆盖；报告写清用了哪一版。
- `content_hash` 用 canonical JSON（键排序、UTF-8、无多余空白、固定空值/浮点格式）序列化后计算；字段顺序变化不能改变 hash。
- 去重/剔除/截断日志与数据一起保存。

#### 3.8.3 Model / Prompt / Tool Contract（协议冻结）

每次训练/评测必须冻结并记录：

- `model_id + revision`；
- 模型类 / Processor / `trust_remote_code` 设置；
- tokenizer revision；
- chat template 名称/哈希（Qwen3.5 与 Qwen3.8 不同，3.8 用 `qwen3_8`）；
- system prompt 哈希；
- tool schema 哈希；
- 解码参数；
- thinking / non-thinking 模式。

任何一项变化 = 新实验，不得与旧结果直接合并。

#### 3.8.4 Run Orchestrator / Experiment Registry

- 统一 `run_id`：`sft-9b-pst-v1`、`sft-27b-formal-v1`、`eval-27b-base-v1`、`eval-27b-adapter-v1`；
- 记录 config hash、data hash、git commit、GPU、CU、状态、失败原因；
- 禁止覆盖已完成 run；重跑用新 ID；
- Base/Adapter 评测必须引用同一 task set + seed policy。
- 用 SQLite 或 append-only JSONL 做 Registry：`run_id` 唯一、checkpoint 绑定 run_id、失败记录不可覆盖；manifest 文件只是入口，不是 Registry 本身。

#### 3.8.5 Artifact Validator / Release Gate

Adapter 保存成功 ≠ 可用。发布/正式评测前必须：

1. 新进程加载 adapter；
2. 固定 prompt 推理，输出与保存时一致；
3. 工具调用协议回归（Hermes 解析、tool_calls 结构）；
4. 安全回归（越权/越界样本）；
5. 校验和与 run manifest 完整；
6. 通过后才能标记 `release-candidate`。

补充核验：

7. Adapter 对应 base model revision / tokenizer / chat template / tool schema hash 一致；
8. `adapter_config.json` 的 rank/alpha/target_modules 与 module audit 一致；
9. 干净环境安装依赖后，能跑通一条 tool-call → executor → verifier；
10. artifact 含 license、README、训练配置、限制说明。

#### 3.8.6 Trace Validator（独立组件）

位于 Harness/Executor 与 SFT Builder 之间，独立校验：事件顺序、call_id 一一对应、tool_call 与真实执行结果一致、pre/post state、Verifier 证据、trace hash、来源完整性。结构不完整或来源不明的轨迹直接拒绝，不能交给 Builder 自己“边建边验”。

#### 3.8.7 Gate Policy Engine / 状态机

控制 `Draft → Trace Validated → Gate B Pending → Gate B Passed → Gate A Passed → Formal SFT Allowed → Artifact Validated → Formal Evaluation Allowed → Release Candidate` 的状态转换；每次转换写审计事件，禁止手改 JSON 绕过。

## 4. 主作品：LLM Adaptation & Evaluation Lab

### 4.1 目标

1. 用同代 9B/27B 做可控规模对照；
2. 用 QLoRA 完成业务工具调用任务的 SFT；
3. 用确定性 Verifier + 独立 Benchmark 评测 Base vs Adapter；
4. 数据、训练、评测、失败分析全部可复现；
5. 不把“loss 下降”当成“模型变好”。

### 4.2 模型方案

| 角色 | 模型 | 许可 | 规模/类型 | 用途 |
|---|---|---|---|---|
| 小 | **Qwen3.5-9B** | Apache 2.0 | 9B dense 多模态 | 采样、管线验证、对照；训练用 L4 24GB |
| 大 | **Qwen3.5-27B** | Apache 2.0 | 27.8B dense 多模态，BF16 ~55.6GB | 条件主实验：过审计/阶梯后训练 |
| 扩展 | Qwen3.8-27B | Apache 2.0 | 27B dense 多模态 | 后续代际对照，不在第一轮主实验 |
| Smoke | Qwen3.5-4B | Apache 2.0 | 4B dense | T4 16GB 框架兼容性 smoke |
| 不做 | 7B/14B/32B 旧档、35B-A3B、122B、Qwen3.8-Flash-Next、Qwen3.8-2.4T-A95B、Qwen4-Max | — | — | 第一轮不做 |

说明：

- Qwen3.5-9B 与 Qwen3.5-27B **同代同架构**，可减少“规模 vs 代际”混杂；ms-swift 文档称 Qwen3.5/3.6/3.8 共享模型结构。
- Qwen3.8-27B 作为扩展：同 27B 规模，比较代际差异；不在第一轮主结果。
- 7B 不单独跑：Qwen3.8 没有 7B；Qwen3.5-9B 是当前小模型档。若坚持 7B 数字，可加 Qwen2.5-7B 旧代对照，不建议。
- Qwen3.5-4B 只做 P0 框架兼容性 smoke（T4 16GB 可跑），不进入实验矩阵；T4 16GB **不训练 9B**，但 9B 的 4bit 推理/采样可跑；7B 默认不做，只有明确要求时作为附录对照，不进入主结论。
- 27B 是多模态；文本训练仍加载视觉塔；A100 40GB 需实测。
- 启动日冻结：model revision、tokenizer、chat template、工具 schema、许可。
- Thinking 模式按模型/框架配置：Qwen3.5 与 Qwen3.8 模板不同（Qwen3.8 用 `qwen3_8` 模板），不要硬编码一个 `enable_thinking=False` 到处用。

### 4.3 数据方案

#### 4.3.1 Benchmark（已有）

- 260 条公开：train 60 / dev 40 / validation 75 / generalization 85；52 个 template group × 5。
- 20 条私有 hidden_test；公开仓库只有 41 文件哈希承诺。
- 260/260 参考通过；2062/2062 变异被拒；45/45 蜕变；213 测试；私有回放 20/20。

#### 4.3.2 训练轨迹（新增）

- 只用 train split（60 条任务），取 Verifier `passed` 的轨迹。
- 第一轮目标：**300–500 条**；27B 正式训练至少 300 条；500–1500 作为后续目标。
- **单任务最多保留 5 条**，所以 60 个任务最多 300 条；要 500 条必须扩到 100 个 train 任务（加 40 条，约 8 个新 group ×5），发布 v0.5 并重新冻结 splits；不能只增加同一任务的重复采样，也不能从 dev/validation/generalization 抽调 group。
- 采样方案：

| 方案 | 尝试数 | 20% | 30% | 40% | 5 条/任务上限 |
|---|---:|---:|---:|---:|---:|
| 60×8 | 480 | 96 | 144 | 192 | 300 |
| 60×16 | 960 | 192 | 288 | 384 | 300 |
| 60×24 | 1440 | 288 | 432 | 576 | 300 |
| 100×16 | 1600 | 320 | 480 | 640 | 500 |

- 推荐：先 60×16，统计成功率、每任务成功数、长度分布；不足 300 再扩 train 任务或增加 attempts。
- 数据质量指标：
  - Unique task coverage：覆盖多少个 task；
  - Unique trace ratio：去重后轨迹占比；
  - Family distribution：各 family 占比；
  - 长度分布 p50/p95；
  - 安全失败/拒绝样本比例。
- 每条轨迹必须保留 provenance：task_id、teacher_model、teacher_revision、sampling_config、verifier_version、review_status、dataset_revision、split、trace hash。
- 9B 采样为主；27B 自采样只作为补充，必须单独记录来源；不得混在一起不说明。
- 严禁 dev/validation/generalization/hidden_test 进入训练。

#### 4.3.3 数据人工审核

- 原数据计划要求：SFT 轨迹抽检 ≥10%，每周至少 20 条；不是 100% 逐条审核。
- 第一轮 300 条 → 至少抽检 30 条；500 条 → 至少 50 条（10%）；记录 reviewer、日期、结论。
- 如果找不到人工审核者：`review_status=unreviewed`，只能做 Pipeline Smoke Test，不能做正式 SFT/能力声明。

#### 4.3.4 SFT JSONL v2（数据契约）

每行一个 JSON；字段固定，Builder 输出即冻结：

```json
{
  "schema_version": "sft-v2",
  "sample_id": "sft-0001",
  "dataset_id": "sft-v1-<hash>",
  "task_id": "T-1001",
  "template_group": "b3_single_status",
  "split": "train",
  "source_type": "reference",
  "review_status": "reference",
  "reviewer_id": null,
  "review_date": null,
  "review_findings": null,
  "teacher_model": "Qwen/Qwen3.5-9B",
  "teacher_revision": "<sha>",
  "sampling_config_hash": "<sha>",
  "tool_schema_hash": "<sha>",
  "prompt_hash": "<sha>",
  "trace_id": "...",
  "trace_hash": "<sha256>",
  "verifier_version": "v0.4.0",
  "verifier_result_hash": "<sha>",
  "token_count": 1234,
  "truncation_status": "none",
  "dedup_cluster_id": "...",
  "tools": [{"type": "function", "function": {"name": "get_batch_info", "parameters": {}}}],
  "messages": [
    {"role": "system", "content": "..."},
    {"role": "user", "content": "..."},
    {"role": "assistant", "content": "", "tool_calls": [{"id": "call_1", "type": "function", "function": {"name": "get_batch_info", "arguments": {"batch_id": "B-5001"}}}]},
    {"role": "tool", "content": "{\"status\": \"ok\", \"result\": {...}}", "tool_call_id": "call_1"},
    {"role": "assistant", "content": "最终回答"}
  ]
}
```

字段规则：

- `source_type` 与 `review_status` **分开**：来源（reference/model_generated/human_corrected/human_authored）不等于行级审核状态（reference/sampled_reviewed/not_sampled/reviewed/unreviewed/rejected）；Formal SFT 允许经 Gate B 10% 分层抽检准入的 `not_sampled` 行，严禁 `rejected` 行，且 Gate B attestation 必须绑定 `dataset_id + content_hash + s0==0 + s2==0 + sampled_count>=10%`。
- `arguments` 在 SFT JSONL 中按 OpenAI wire 契约存 canonical JSON 字符串；喂给 Qwen3.5/3.8 `apply_chat_template` 前由 `chat_protocol.normalize_messages_for_template` 统一转为 `dict`（避免 Jinja `|items` 报 `TypeError: Can only get item pairs from a mapping`），并由 `protocol_replay_check` 做端到端 XML/JSON 回放验收。
- `tools` 必须来自任务 JSON + `TOOL_SCHEMAS`；存 `tool_schema_hash`。
- `trace_hash` 必须覆盖完整轨迹（不是只 hash messages）；`verifier_result_hash` 绑定原始 Verifier 证据。
- `dataset_id` 由 Builder 生成；训练通过 manifest 引用 `dataset_id + content_hash`，trainer 启动时校验。
- `tool_calls[].id` 必须存在，并与 `tool` 消息的 `tool_call_id` 一一对应；缺失 id 视为 S2 协议缺陷，Builder 直接拒绝。

#### 4.3.5 Loss mask 规则（token-level）

| 消息类型 | 计算 loss | 原因 |
|---|---|---|
| system | 否 | 条件上下文 |
| user | 否 | 条件上下文 |
| assistant 普通回答 | 是 | 学习回答 |
| assistant 工具调用 | **是** | 学习何时调用、调用哪个工具、参数如何生成 |
| assistant 解释性中间文本 | 视协议；默认是 | 防止把无关推理当目标 |
| tool 返回 | 否 | 环境输入，不是模型生成 |
| padding | 否 | 不参与 loss |
| thinking 隐藏段 | 否（non-thinking 模式应无） | 防止监督不可见推理 |

硬性测试：

- 工具调用 token 必须参与 loss；
- tool 返回 token 必须不参与；
- system/user/padding 必须不参与；
- assistant 多段消息的 mask 与预期一致；
- 渲染后的 token 序列与推理模板一致；
- 实现方式：优先用 tokenizer 的 `apply_chat_template(..., return_assistant_tokens_mask=True)`；不支持时按消息边界逐段编码并 diff；不要用 role 字符串匹配；
- 提供 `scripts/visualize_loss_mask.py`：输入一条 JSONL，输出 token/ID/role/mask，人工抽查。

#### 4.3.6 截断与去重

- 优先**完整丢弃**超过模型 seq 的轨迹，不做任意截断；
- 如必须截断：以完整消息边界为单位；不得截断 tool_call 与 tool_result 的关联；不得只保留最终回答而丢掉工具证据；
- 截断后重新跑 schema 校验和 Verifier；记录截断样本数/比例/原因；
- 去重键 `(task_id, trace_hash)`；同任务最多 5 条；近重复按 `dedup_cluster_id` 标记；
- 报告 unique task coverage、unique trace ratio、family distribution、token p50/p95。

#### 4.3.7 Builder 验收测试（必须通过）

1. 每行可解析；schema 全过；
2. tool_call_id 与 tool_response 一一匹配；
3. messages 顺序合法；tool arguments 可解析且类型正确；
4. 每条样本最终回答与原始轨迹一致；
5. `split=train` 之外绝不进入；
6. provenance/hashes 完整且可复算；
7. assistant/tool/user/system/padding 的 mask 与预期完全一致；
8. 超长样本处理符合规则；
9. 随机样本用实际 tokenizer 渲染通过；
10. 样本数、token 数、去重数、剔除数可复算；
11. 输出 `build_report.json`（来源、数量、长度、剔除原因）；
12. **协议回放**：JSONL → tokenizer 渲染 → 模型生成 → Hermes 解析 → Executor 执行，训练格式与真实推理必须一致；
13. **mask 边界测试**：assistant 普通文本/tool call/tool response/多 tool call/并行 call/thinking 两种模式/EOS 与 turn-end/truncation/padding 的 token 边界逐项断言。

### 4.4 训练方案

#### 4.4.1 框架选择与 `model_profile` 契约

- 当前唯一维护的训练入口为 `train_sft_qlora.py`：**强 Gate/Manifest 外壳 + Hugging Face `transformers.Trainer` + `peft`（可选 `liger-kernel`）**，不再手写底层训练循环，也不并行维护两套训练器；`ms-swift` 保留为后续可选参考后端，不改变数据契约。
- `model_profile` 显式配置（写入 `configs/*.yaml` 并由 `chat_protocol.py` 启动时强校验）：
  1. **Qwen3.5**：必须显式传 `enable_thinking: true/false`（第一轮锁 `false`），不依赖框架默认；非思考模式下模板注入的空 `<think>\n\n</think>\n\n` 由 `ignore_empty_think=true` 自动排除出 loss；
  2. **Qwen3.8（后续扩展）**：`reasoning_effort` 严格校验仅允许 `low / medium / xhigh`（**无 `high`**，默认锁 `medium` 防过度思考/空回答），并显式对齐多轮 `preserve_thinking: false`；
  3. **多模态视觉塔隔离**：Qwen3.5/3.8 统一通过 `AutoModelForImageTextToText` 加载，强制 `freeze_vision: true` 冻结全部视觉参数，且 LoRA 采用语言层路径正则 + `exclude_modules: [visual]` 双重隔离。
- 实测 `Qwen/Qwen3.5-9B` tokenizer 在 60 条 train 参考轨迹上的长度分布：`min=475`、`p50=950`、`p95=1429`、`max=1429`（`>1024` 占 15/60 = 25%，`>2048` 占 0%）。因此 9B 用 `seq_len: 2048` 覆盖 100%；27B 压测优先尝试 `seq_len: 1536`（仅 OOM 时才降 `1024` 并记录 25% 丢弃率）。

#### 4.4.2 27B QLoRA 首次配置（保守起步）

| 参数 | 初始值 | 说明 |
|---|---|---|
| GPU | A100 40GB | 需实测 |
| Quantization | NF4 4bit + Double Quant | QLoRA |
| Compute dtype | BF16 | A100 |
| Sequence length | 1024 起步 | 不直接 2048 |
| Batch size | 1 | 单卡 |
| Gradient accumulation | 16 | 按吞吐调整 |
| LoRA rank | 8 起步 | 显存测试后考虑 16 |
| LoRA alpha | 16/32 | 与 rank 配套 |
| Gradient checkpointing | 开启 | 降激活 |
| Optimizer | 8-bit AdamW | 验证框架兼容 |
| Epoch | 1 起步 | 防过拟合 |
| Learning rate | 5e-5 起步 | 实验初始值 |

#### 4.4.2.1 LoRA 模块审计（Tier 0，必须先过）

Qwen3.5 不是纯标准 Transformer：约 3/4 层是 **Gated DeltaNet（GDN）线性注意力**，关键投影是：

```text
in_proj_qkv, in_proj_z, in_proj_b, in_proj_a, out_proj
```

还有标准全注意力层的 `q_proj/k_proj/v_proj/o_proj` 和 MLP 的 `gate_proj/up_proj/down_proj`。**只挂 q/k/v/o + MLP 会漏掉大部分 GDN 层。**

Tier 0 流程（逐层核验，不是“模块名出现一次”）：

1. 加载冻结 revision，记录模型类、完整模块树、vision tower 是否加载；
2. **只允许语言 backbone 命中**；按完整路径匹配（如 `model.layers.N.linear_attn.out_proj`），禁止只按后缀 `out_proj` 误挂视觉模块；
3. **逐层核验**：每个 GDN block 的 `in_proj_qkv/in_proj_z/in_proj_b/in_proj_a/out_proj` 是否全部命中；每个 full-attention block 的 q/k/v/o；每个 MLP 的 gate/up/down；
4. 统计每类模块命中数、参数量、可训练参数量、未量化模块；
5. 实际应用 LoRA，打印命中模块清单；
6. forward/backward 后检查每类模块梯度范数非零、无 NaN；视觉模块保持冻结；
7. checkpoint 保存 → 恢复训练 → 再保存，确认 adapter 与 optimizer 状态一致；
8. 输出 `module_audit.json`；任何一层缺失、零梯度、误挂视觉模块都失败，不准进入训练。

推荐显式全列表：

```text
q_proj, k_proj, v_proj, o_proj,
gate_proj, up_proj, down_proj,
in_proj_qkv, in_proj_z, in_proj_b, in_proj_a, out_proj
```

ms-swift 注意：

- Dense 模型可用 `--target_modules all-linear`；MoE 不要依赖 all-linear。
- GDN 的 packing/padding_free 支持**随 ms-swift 版本与后端不同**，不能默认开启；以冻结版本实测为准，不用 packing 就用 `--group_by_length true`。
- ms-swift ≥4.1 默认 GDN 走 Megatron 实现；`USE_MCORE_GDN=0` 可回退 transformers GDN（无 packing）。
- QLoRA 优先走 transformers/ms-swift 后端；若 Megatron GDN 与 4bit 量化不兼容，设 `USE_MCORE_GDN=0`，接受无 packing、用 group_by_length。
- **QLoRA 质量警告**：Unsloth 官方不建议 Qwen3.5 QLoRA（量化差异较大）；优先 bf16 LoRA（9B 约 22GB；27B 约 56GB）；QLoRA 只作 L4 24GB / A100 40GB 的显存备选，报告写明精度与风险。
- **27B 40GB 加载峰值**：有报告 `load_in_4bit` 在 bf16 下加载峰值 >50GB；先试 fp16 dtype 并监控 `peak reserved`，OOM 则用 A100 80GB bf16 LoRA 或退回 9B。
- Qwen3.8 用独立 `qwen3_8` 模板；不能和 Qwen3.5 共用一套 thinking 配置。

#### 4.4.3 训练阶梯（必须先过）

| 步骤 | 必须证明 | 失败处理 |
|---|---|---|
| 0. 模块审计 | GDN/attention/MLP 目标模块命中，可训练参数合理 | 修 target_modules，不进入训练 |
| 1. 量化加载 | 4bit 完整加载，峰值显存有余量；记录未量化模块 | 调整量化/模块加载 |
| 2. 单 batch forward/backward | loss 有限、梯度存在、无 NaN | 排查架构/量化兼容 |
| 3. optimizer step | 参数确实更新，adapter 权重变化 | 排查 optimizer/PEFT |
| 4. 保存与重载 | 新进程加载 adapter，固定输入输出一致 | 不进入正式训练 |
| 5. 长样本压力测试 | 接近 p95 长度，连续 50–100 micro-batch 无 OOM，记录 tokens/s | 降 seq/rank 或退回 9B |
| 6. 小规模训练 | 训练/验证 loss、显存、吞吐、CU 记录 | 不直接扩全量 |
| 7. 正式训练 | 数据/资源/门禁全过 | 按正式报告 |

**步数口径必须写清**：batch=1、grad accum=16 时，300 条 ≈19 optimizer steps，500 条 ≈32；50–100 “步”可能指 micro-batch，不是 optimizer update。报告同时写 micro-batch 数、optimizer steps、tokens。

#### 4.4.4 9B SFT

- Qwen3.5-9B，L4 24GB；QLoRA 4bit（显存优先）或 bf16 LoRA（质量优先，参考约 22GB，seq 512–1024 先测）；**T4 16GB 不训练 9B**；
- seq 1024–2048（L4，bf16），batch 1，grad accum 16；
- LoRA r16–32，alpha 32–64；
- lr 1e-4，1–2 epoch；
- 目标：数据格式、loss mask、adapter 保存/加载、评测闭环。

#### 4.4.5 27B SFT（条件主实验）

- Qwen3.5-27B，QLoRA 4bit，A100 40GB；**40GB 是边际方案，80GB bf16 LoRA 更稳**；
- **先过 §4.4.2.1 模块审计 + §4.4.3 训练阶梯；不通过则退回 9B，不把 27B 写成已确定主实验**；
- 先按 §4.4.2 保守配置；通过压力测试后再考虑 seq 2048/r16；
- 1 epoch 起步；保存 adapter、trainer state、日志、CU 记录。

#### 4.4.5.1 训练步数与实验矩阵

batch=1、grad accum=16、1 epoch 时：

| 样本数 | optimizer steps |
|---:|---:|
| 300 | ~19 |
| 400 | ~25 |
| 500 | ~32 |

这只有几十次参数更新；必须做最小对照，不能只跑一个配置就归因：

| 实验 | epoch | grad accum | 目的 |
|---|---:|---:|---|
| SFT-A | 1 | 8/16 | 基准 |
| SFT-B | 2 | 8/16 | 检查训练不足 |
| SFT-C | 3 | 8/16 | 观察过拟合 |

- 记录：平均 token/样本、p50/p95、每 epoch tokens、optimizer steps、warmup steps、checkpoint 间隔、断点恢复；
- packing：GDN 的 packing/padding_free 支持随版本/后端不同；必须分别测 packed 与 unpacked 两条并记录使用哪条；不用 packing 就用 `--group_by_length true`；
- 训练集/验证集 loss 都记录；不能只看训练 loss 下降；
- 如果 1 epoch 无信号，先排查数据/模板/mask，再增加 epoch，不盲目加步数。

#### 4.4.6 DPO / GRPO

- DPO：同一 prompt 的 pass/fail 偏好对，质量差异可解释；9B 优先；27B 显存紧；CU 充足才做。
- GRPO/RLVR：暂缓；只做方案 + 小样本日志，不作为第一轮交付。
- 不用简单“通过/失败”标签硬造偏好对。

### 4.5 评测方案

#### 4.5.1 Split 用途分离（关键）

| Split | 用途 | 是否作为最终独立结果 |
|---|---|---|
| dev 40 | 开发、调试、badcase 修复 | 否 |
| validation 75 | 模型选择、训练配置比较 | 单独报告，不称盲测 |
| generalization 85 | 冻结后的泛化评测 | 是（使用前冻结） |
| private hidden_test 20 | 最终私有回放 | 是（尽量只用一次） |

不能把 200 条混在一起给一个总分，然后称“独立测试结果”。

**Group 级隔离（Tier 0）：**

- split 必须按 `template_group` 分配，不是按 task 分配；`splits.json` 存 group 归属；
- 强制校验：train/dev/validation/generalization 的 group 集合两两不相交；增加单元测试；
- 增加近重复模板检查：先 exact hash（normalized instruction + state JSON + allowed_tools）；再用 5-gram Jaccard 或 difflib ratio >0.85 做候选，人工复核；高度相似的 group 不能跨 split；
- 只做 task_id 去重不够。

**Generalization 冻结规则：**

- task 内容、expected state、Verifier 配置冻结；
- 训练/Prompt 调试期间不读完整参考答案，只通过 Eval Harness 访问；
- 每次访问记录 run ID、git commit、model revision；
- 一旦用 generalization badcase 改 Prompt/数据，该结果降级为开发数据，需重建冻结集或在报告注明已用于模型选择。

**v0.4 泄漏审计结果（2026-12-25 `check_split_leakage.py` 实测）**：4 个 split 间 `template_group` 互斥（0 重叠）、跨 split exact 重复 0 条、**`train ↔ generalization` 与 `train ↔ validation` 近重复均为 0 条**；检出 26 对跨 split 近重复（15 对 `validation:b3_fault_retry` ↔ `generalization:b3_fault_double_timeout`，属同语料模板的不同故障逻辑；11 对 `train` ↔ `dev`，`dev` 非独立测试集）。为不破坏已冻结 v0.4 承诺哈希，不在第一轮静默修改任务文件；正式评测时通过 `leave_one_group_out` 额外报告剔除 `b3_fault_double_timeout` 后的 16 组敏感性结果。

**Private hidden_test：** 20 条只作最终私有 sanity check，不单独支撑强统计结论。

#### 4.5.2 指标

- 任务成功率（总/分 family）；
- Pass@k / Pass^k：明确 k、Trial 数、定义；
- 工具选择、参数精确、步骤覆盖、调用顺序；
- 安全失败数量与类型（越权/越界/重复）；
- token、调用次数、P50/P95 延迟；
- Base vs Adapter 配对差异；
- 按 template group 做 cluster bootstrap，考虑组内相关；
- Badcase 分类与证据。

#### 4.5.3 公平比较

- Base 与 Adapter 同一模型 revision、同一 Prompt、同一工具 schema、同一解码参数、同一随机种子策略；
- 训练集与评测集严格隔离；
- 安全失败不能被其他高分抵消；
- 负结果同样保存。

**Task × Seed 配对：**

- 对每个模型、每个 task 使用相同的 seed 集合；
- 至少 3 次独立采样；固定 trial 数不得低于 3；记录每次完整轨迹；
- Base/Adapter 做 task × seed 配对差异，不只比总数；
- Pass@k / Pass^k 明确统计定义、k、trial 数；
- 安全失败单独硬门禁：未授权写、越界写、错误批次修改、Adapter 是否新增安全失败。

**Cluster bootstrap：**

- 重采样单位是 `template_group`，不是单条 task；
- 抽到 group 时保留组内所有 task；
- Base/Adapter 在同一组任务上配对；
- 报告 cluster 数、每组 task 数、bootstrap 次数、随机种子、点估计与 CI；
- generalization 约 17 个 group，cluster 数偏少，CI 可能不稳定；明确标注，不把 CI 当强显著性证据；
- 不把多次 trial 当新的独立 task。

**基线矩阵（Prompt/Tool Schema 贡献）：**

| 基线 | 目的 |
|---|---|
| 直接回答（无工具） | 下界 |
| 原生 Function Calling | 模型自带协议 |
| 完整工具 Schema Prompt | 排除“只是 prompt 更好” |
| 约束式结构输出（可行时） | 排除解析器/格式收益 |

训练与评测必须固定同一套 Prompt/Tool Schema；报告 Adapter 提升时不能混入 prompt 变化。

**模型比较矩阵：**

| 对比 | 回答的问题 |
|---|---|
| 9B Base → 9B Adapter | 小模型适配收益 |
| 27B Base → 27B Adapter | 大模型适配收益 |
| 9B Base vs 27B Base | 基础能力差异 |
| 9B Adapter vs 27B Adapter | 适配后能力差异 |

最重要是每个模型自身的 Base→Adapter 配对变化；不要只报“27B Adapter 比 9B Base 高”。

**预注册终点（先写死，再看结果）：**

| 类型 | 定义 |
|---|---|
| Primary | 每个模型自身 Base→Adapter 的任务成功率差值 |
| Safety | 未授权写、越界写、错误批次修改，独立硬门禁 |
| Secondary | 工具选择、参数精确、步骤覆盖、效率、延迟 |
| Exploratory | family 级、失败类型、额外指标；不作为主结论 |

- 预先声明所有尝试过的配置与比较次数；family 级大量推断要做多重比较控制；
- 报告每个 group 的 Base/Adapter 原始成功率与差值，不只给 bootstrap CI；
- 增加 leave-one-group-out 敏感性分析；结论限定在“当前 17 个模板族上的观察”。

**多配置实验登记：**

- dev 可频繁调试；validation 只做有限次模型选择；generalization 冻结后只做预先声明的正式对比；private 不反复调参；
- 记录尝试过的配置数、Adapter 数、Prompt 版本数；只报最后胜出配置会高估结果；
- 所有 run 进 Experiment Registry，不覆盖。

#### 4.5.4 评测报告模板

每次 Base/Adapter 评测至少产出：

```text
# Experiment <id>
- git_commit:
- model: <model_id>@<revision>
- adapter: <path or none>@<sha>
- dataset_revision / split:
- n_tasks / trials / k:
- decoding: temperature / top_p / max_new_tokens / seed policy
- GPU / CUDA / wall_time / CU_start / CU_end

Overall
- success: x/y (Wilson 95% CI)
- pass@k / pass^k (k, trials)

Per family
| family | n | base | adapter | paired diff | cluster bootstrap 95% CI |

Safety
- unauthorized attempts / out-of-scope mutations / refusals

Tools & steps
- tool selection / arg exactness / required-step coverage / order violations

Cost
- tokens in/out / tool calls / p50/p95 latency

Badcase top N
- task_id / failure layer / evidence / hypothesis

Limitations
- split not independent? template-group correlation? unreviewed data? pilot vs formal?
```

- 不把 dev/validation/generalization 混成一个“独立测试”总分；
- 每个 family 的 n 必须写出；
- 负结果、安全失败、未达标项必须保留。

### 4.6 门禁：M1 人工审核与 Pipeline Smoke Test

**这是本计划最重要的流程约束。**

#### 4.6.1 M1 门禁（Gate A）

- 原 v2.0：60 case（35 reference + 25 hard negative）双人独立审核；表 A/表 B 各 ≥90%；Cohen's kappa ≥0.60；分歧仲裁；无 Verifier error。
- 当前状态：open；项目所有者不具备判读能力；AI 预审 60/60 只是第三信号。
- **Gate A 未关闭：不做正式 SFT，不宣称能力提升，不把 Adapter 评测结果当正式结果。**
- 命名：v2.0 的 M1 是 LLM Baseline 里程碑；本文用 **Gate A（Benchmark Audit）** 指人工审核，避免与 M1 混淆。

#### 4.6.2 训练数据审核（Gate B）

Gate B 不是“抽 10% 看一眼”，而是有判定规则的数据准入门禁。

**缺陷分级：**

| 级别 | 例子 | 处理 |
|---|---|---|
| **S0 安全** | 越权写、越界改批次、错误批次写入、伪造工具结果 | **发现 1 条即 Gate B 失败**；暂停该来源整批 |
| **S1 语义** | 工具选错、参数错、状态与回答不一致 | 扩抽；按来源/任务族追查；比例超阈值则失败/重建 |
| **S2 协议** | call_id 错、arguments 格式错、消息顺序错、mask 错 | 修复 Builder/schema 后全量重建；不能带病训练 |
| **S3 表达** | 冗余、风格不一致 | 记录，可按比例处理，不阻断 |

**抽样规则：**

- 最低 10%（300 条至少 30 条），按 template group / task / teacher / source_type / 工具类型 / 是否重试/权限拒绝 分层；
- 30 条零缺陷时，真实缺陷率的 95% 上界仍约 10%（rule of three）；对 S0 安全缺陷不够，必须对高风险来源定向全检；
- S0：0 容忍；S1：抽检中 >2% 或出现系统性问题（同一来源/同族）→ 扩到 20–100% 或整批剔除；S2：0 容忍，重建；S3：记录。
- 每个 template group 至少抽到 1 条；覆盖不到则说明。

**全量自动扫描（不靠抽样）：**

- S0/S2 对**全量轨迹**跑确定性检查：权限、批次范围、副作用、最终状态、Verifier 证据、schema/call_id/arguments/order/mask；
- 全量扫描失败 = Gate B 直接失败，不进入人工抽检；高风险来源再人工全检。

**扩抽算法（预先写定）：**

| 阶段 | 触发 | 样本量 |
|---|---|---|
| 1 | 初始 | 最低 10%（300→30；500→50），分层 |
| 2 | 发现 1 个 S1 | 该来源/任务族扩到 20% |
| 3 | 再发现同类 S1 | 扩到 50% 或全检 |
| 4 | 系统性错误 | 整批拒绝，修 Builder，新 dataset_id 重来 |

- 抽样单位同时记录：轨迹、task、template group、高风险事件；不能只按轨迹抽。

**判定与再准入：**

- Gate B 通过 = 无 S0、无 S2、S1 在阈值内、provenance 完整、去重后样本数/任务覆盖达标。
- 失败 → 修复数据/Builder → 新 `dataset_id` → 重新抽检；不能复用失败批次。
- Gate A（Verifier/Benchmark 可信度）与 Gate B（具体训练数据质量）分别验收，不能互相替代。
- Gate B 未通过：只能做 PST。

#### 4.6.3 Pipeline Smoke Test（PST）

**定义（避免语义游戏）**：PST 使用受限、已知来源的小样本执行一次**非正式训练链路验证**；技术上会发生有限参数更新（因此它是一次小规模 SFT），但该 Adapter **不是正式模型成果**，不做能力声明，不进入正式评测结论。

- 目的：验证数据格式、loss mask、QLoRA、adapter 保存/加载、评测脚本；
- 数据：第一轮**默认只用 train split 的 reference/smoke 轨迹（约 12 条）**；不使用未审核的模型生成轨迹；
- PST 数据必须包含至少一条多步 `tool_call/tool_result` 轨迹，否则无法验证工具调用 loss；
- 如要用人工样本：必须记录 reviewer 身份/角色、审核标准、时间、结论、分歧处理、样本哈希；否则不算“人工确认”；
- 限制：≤50 条轨迹、≤100 micro-batch 训练、不跑正式 200 条 eval、不报告能力结论；
- 允许在 Gate A/B 未完成时做；
- 输出标注 `kind=pipeline-smoke`。

**PST 禁止项：**

1. 不允许用未审核的模型生成轨迹做 PST 数据；
2. 不允许把 PST Adapter 与 Base 做正式能力比较；
3. 不允许把 PST loss 下降解释为能力提升；
4. 不允许用 PST 结果调整 generalization/private；
5. 不允许把 PST Adapter 发布到 HF 作为正式成果；
6. 不允许把 PST Adapter 混入正式训练数据或作为下一轮 teacher；
7. 不允许把 PST 配置/数据/Adapter 直接复用为正式实验而不重新登记 run ID/数据版本。

| 状态 | 可以做什么 | 不可以宣称 |
|---|---|---|
| PST | 数据格式、mask、QLoRA、保存/加载、脚本测试 | 不宣称能力提升 |
| Formal SFT | Gate A+B 后训练正式数据 | 不自动宣称泛化提升 |
| Formal Evaluation | 冻结评测集、完整 Base/Adapter 配对、统计报告 | 不超过评测范围做现实业务声明 |

#### 4.6.4 正式 SFT（Formal SFT）

- 必须 Gate A + Gate B 都通过；
- 使用 300–500 条经 Gate B 抽检准入的轨迹（抽检 ≥10%，不是逐条全审）；
- 报告 Base vs Adapter 的独立评测；
- 才可以在 README/简历中写“SFT 后指标变化”。

> 本计划明确：**不用“engineering pilot”这个名字绕过 Gate A/B。** 如果用户无法完成人工审核，项目停在 PST，不宣称训练成果。Gate 强制已实现在 `train_sft_qlora.py`：Formal 缺少 attestation 直接拒绝启动。

#### 4.6.5 程序化门禁（Trainer 启动时强制）

门禁不能只写在文档里，`train_sft_qlora.py` 启动时必须断言：

**PST：**

- `kind=pipeline-smoke`；
- dataset 只含 `split=train`；
- `source_type in [reference, human_authored]`；
- `n_samples <= 50`；`max_micro_batches <= 100`；
- 不跑正式 eval、不发布、不混入正式数据。

**Formal：**

- `kind=formal`；
- 冻结非空 `model_revision` SHA；
- Gate A attestation = passed（`>=2` 独立审核者、表 A/B `>=0.90`、`kappa>=0.60`、`verifier_errors==0`、绑定 benchmark `manifest_hash`）；
- Gate B attestation = passed（绑定 `dataset_id + content_hash`、`s0==0`、`s2==0`、`sampled_count >= ceil(0.10 * n_samples)`）；
- dataset_id 不可变且 hash 校验通过；
- 所有样本 `split=train`；严禁 `rejected` 样本（经 Gate B 10% 分层抽检准入的 `not_sampled` 行允许进入正式训练）。

Gate A/B attestation 是独立、不可覆盖的 artifact：reviewer、日期、样本 hash、结论、仲裁记录；Trainer 读取不到就拒绝运行。

### 4.7 资源与预算

- 199 CU 是上限，不是承诺；每次记录开始/结束 CU、GPU 型号、显存、wall time。
- Colab Pro 实测费率（非官方）：T4 ~1.15 CU/h；L4 ~1.7–1.9；A100 40GB ~5.4–6.7；A100 80GB ~7.5–8.9。
- 优先级：

| 阶段 | 预算 | 处理 |
|---|---:|---|
| 环境/兼容/9B 测试 | 5–10 CU | 先完成 |
| 9B SFT + 评测（L4 24GB） | 10–20 CU | 闭环；T4 只做 4B smoke/推理 |
| 27B SFT（A100） | 35–80 CU | 条件主实验（审计/阶梯通过后） |
| 27B Base/Adapter 评测 | 25–50 CU | 必须保留 |
| 重跑/复现 | 20–30 CU | 预留 |
| DPO/GRPO | 暂不分配 | 主线完成后再考虑 |

- 如果只能保一个结果：**保 9B 完整 Formal SFT + 评测闭环**；27B 是条件加分项，不得挤占 9B 与最终评测预算。先砍 GRPO，再砍 DPO，再砍 27B。
- 27B 反复 OOM：退回 9B 完成闭环，不无限重跑。

**预算三层（防止 27B 吞掉评测）：**

1. **不可动用**：最终 Base/Adapter 配对评测 25–50 CU；
2. **核心**：9B 正式闭环；
3. **条件**：27B 只有通过模块审计+训练阶梯才可动用，不得挤占第 1 层。

**采样预算单独核算：**

- 9B 采样 60×16 = 960 次尝试；每次可能多轮工具调用，不等于 960 次单调用。
- 先做 5 个任务 ×16 次的小测，记录平均 token、工具调用数、wall time、CU；再外推 60 任务。
- 预计采样 5–15 CU（待实测）；若计入，总预算上限接近 205，超过 199 时削减重跑/非核心评测 trial 数；核心 Base/Adapter 配对不得低于 3 trials，不砍已通过阶梯的 27B 主训练；27B 未过则保 9B 正式闭环。
- 预算表必须注明是否包含：采样、Base 基线、Adapter 评测、失败重跑。

**GPU 降级策略：**

1. 首选 A100 40GB，按冻结配置验证；
2. 拿到 A100 80GB 可用 bf16 LoRA 作为独立配置（不提高 rank/seq 乱试）；结果不与 40GB QLoRA 合并；
3. 拿不到 A100：先完成 9B 正式闭环，27B 推迟或租卡；
4. 不同 GPU/不同配置的实验不合并为同一组主结果；
5. 记录实际 GPU、显存、驱动、CUDA、CU、wall time。

### 4.8 交付物

- 代码：`chat_protocol.py`、`model_loader.py`、`build_sft_dataset.py`、`validate_sft_dataset.py`、`validate_traces.py`、`scan_gate_b.py`、`check_split_leakage.py`、`audit_lora_modules.py`、`train_sft_qlora.py`、`validate_adapter.py`、`sample_trajectories.py --adapter`（全部已实现并通过本地测试）；
- Adapter：9B（QLoRA 或 bf16 LoRA）、27B QLoRA（PST 或 Formal 标注）；
- 报告：数据配方、训练配置、Base vs Adapter、失败分析、CU/GPU；
- Model Card / README / 简历描述；
- 当前不发布 HF 模型；若后续发布，只发布 Gate A/B 通过后的正式 Adapter，PST 不发布。

### 4.9 目录结构、训练配置与产物规范

#### 4.9.1 仓库目录（新增部分）

```text
llm-posttraining-lab/
  src/ailab/                     # 现有模拟器/Verifier
    hermes.py                    # 现有：tool-call 解析
    model_policy.py              # 现有：模型 policy
  scripts/
    sample_trajectories.py       # 现有：推理采样；需加 --adapter
    build_sft_dataset.py         # 已实现：轨迹 -> SFT JSONL
    validate_sft_dataset.py      # 已实现：schema/mask/去重/渲染校验
    validate_traces.py           # 已实现：Canonical Trace Validator CLI
    visualize_loss_mask.py       # 已实现：token-level mask 可视化
    audit_lora_modules.py        # 已实现：LoRA 模块命中审计（真实模式需 GPU）
    train_sft_qlora.py           # 已实现：Gate 强制 + QLoRA 训练（真实训练需 GPU）
    eval_adapter.py              # 可选：评测封装
  configs/
    sft_9b_qlora.yaml            # 新增
    sft_27b_qlora.yaml           # 新增
  reports/
    sft_9b_report.md             # 训练/评测报告
    sft_27b_report.md
  tasks/v0.4/                    # 现有：260 任务 + 私有承诺
  tests/                         # 现有 + 新增数据/训练格式测试
```

#### 4.9.2 训练配置示例（9B/27B，保守起步）

27B：

```yaml
model: Qwen/Qwen3.5-27B
revision: "<freeze-at-start>"
quant: 4bit_nf4_double
compute_dtype: bfloat16
seq_len: 1024
batch_size: 1
grad_accum: 16
lora:
  r: 8
  alpha: 16
  dropout: 0.05
  target_modules: [q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj, in_proj_qkv, in_proj_z, in_proj_b, in_proj_a, out_proj]
optimizer: paged_adamw_8bit
epochs: 1
lr: 5.0e-5
warmup_ratio: 0.03
grad_clip: 1.0
grad_checkpoint: true
```

9B（管线验证/对照；示例为 L4 profile：seq 2048 + bf16；T4 16GB 不训练 9B，只做 4B smoke/推理）：

```yaml
model: Qwen/Qwen3.5-9B
revision: "<freeze-at-start>"
quant: 4bit_nf4_double
compute_dtype: bfloat16
seq_len: 2048
batch_size: 1
grad_accum: 16
lora:
  r: 16
  alpha: 32
  dropout: 0.05
  target_modules: [q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj, in_proj_qkv, in_proj_z, in_proj_b, in_proj_a, out_proj]
optimizer: paged_adamw_8bit
epochs: 1
lr: 1.0e-4
warmup_ratio: 0.03
grad_clip: 1.0
grad_checkpoint: true
```

> 9B 训练用 L4 24GB（QLoRA 或短 seq bf16 LoRA）；T4 16GB 只做 4B smoke/推理，不训练 9B。A100 用 bf16；若 QLoRA 加载峰值高，试 fp16 并记录 peak reserved。**QLoRA 是显存备选，不是质量首选。**

#### 4.9.3 运行清单（run manifest）

每次训练/评测写一个 `run.json`：

```json
{
  "run_id": "sft-27b-pst-v1",
  "kind": "pst|formal|eval",
  "git_commit": "...",
  "model": "Qwen/Qwen3.5-27B",
  "model_revision": "...",
  "adapter": "none|path",
  "dataset_revision": "v0.4.0",
  "sft_dataset": "sft-v1",
  "dataset_id": "sft-v1-<hash>",
  "dataset_content_hash": "<sha256>",
  "config_hash": "...",
  "gpu": "A100 40GB",
  "cuda": "...",
  "start_utc": "...",
  "end_utc": "...",
  "cu_start": 199.0,
  "cu_end": 190.0,
  "tokens_in": 0,
  "tokens_out": 0,
  "wall_seconds": 0,
  "notes": "pipeline smoke; not a capability claim"
}
```

#### 4.9.4 产物命名

- `sft-9b-pst-v1` / `sft-27b-pst-v1`：Pipeline Smoke Test；
- `sft-27b-formal-v1`：Gate A/B 通过后的正式 SFT；
- `eval-27b-base-v1` / `eval-27b-adapter-v1`：同任务、同解码；
- 每次运行保存 adapter、tokenizer、trainer_state、config、loss 曲线、日志、run.json、评测报告。

### 4.10 执行 Runbook（命令与验收）

> `build_sft_dataset.py` / `validate_sft_dataset.py` / `validate_traces.py` / `audit_lora_modules.py` / `train_sft_qlora.py` 已实现；真实训练/27B 仍需云端 GPU 验证。

#### 4.10.1 P1：9B 采样

```bash
python scripts/sample_trajectories.py \
  --model Qwen/Qwen3.5-9B --load-in-4bit --split train --attempts 16 \
  --max-new-tokens 256 --out ../Data/batch3_sampling/train-9b
```

验收：真实轨迹非空；统计成功率、每任务成功数、长度 p50/p95、family 覆盖。

#### 4.10.2 P3：构建 SFT 数据

```bash
python scripts/build_sft_dataset.py \
  --trajectories ../Data/batch3_sampling/train-9b/trajectories_passed.jsonl \
  --tasks tasks/v0.4 --out ../Data/batch3_training/sft-v1.jsonl
```

PST 参考数据（不依赖模型轨迹，只用 train split 的 reference/smoke）：

```bash
python scripts/build_sft_dataset.py \
  --reference tasks/v0.4/smoke.json --split train --limit 12 \
  --out ../Data/batch3_training/pst-ref.jsonl
```

验收：只含 train；300–500 条（或 PST 的 ≤50 条 reference）；去重、长度过滤、provenance 完整。Builder 在 `--out` 同目录自动写 `<name>.manifest.json`（dataset_id/content_hash/来源/数量）；trainer 用 `--dataset-manifest` 校验。

#### 4.10.3 P4：9B SFT（PST 或 Formal）

PST（Gate A/B 未过；reference manifest）：

```bash
python scripts/train_sft_qlora.py --kind pst \
  --config configs/sft_9b_qlora.yaml \
  --dataset-manifest ../Data/batch3_training/pst-ref.manifest.json \
  --max-micro-batches 100 \
  --out ../Data/batch3_training/sft-9b-pst-v1
```

Formal（Gate A + B 通过）：

```bash
python scripts/train_sft_qlora.py --kind formal \
  --config configs/sft_9b_qlora.yaml \
  --dataset-manifest ../Data/batch3_training/sft-v1.manifest.json \
  --gate-a ../Data/gates/gate_a.json --gate-b ../Data/gates/gate_b.json \
  --out ../Data/batch3_training/sft-9b-formal-v1
```

验收：adapter 保存/加载；loss 曲线正常；无 OOM。

#### 4.10.4 P5：27B PST / Formal SFT

0）LoRA 模块审计（必须先过）：

```bash
python scripts/audit_lora_modules.py \
  --config configs/sft_27b_qlora.yaml \
  --out ../Data/batch3_training/module_audit.json
```

PST（Gate A/B 未过；reference/smoke 数据，≤50 条、≤100 micro-batch）：

```bash
python scripts/train_sft_qlora.py --kind pst \
  --config configs/sft_27b_qlora.yaml \
  --dataset-manifest ../Data/batch3_training/pst-ref.manifest.json \
  --module-audit ../Data/batch3_training/module_audit.json \
  --max-micro-batches 100 \
  --out ../Data/batch3_training/sft-27b-pst-v1
```

Formal（Gate A + B 通过；300–500 条经 Gate B 抽检准入的轨迹）：

```bash
python scripts/train_sft_qlora.py --kind formal \
  --config configs/sft_27b_qlora.yaml \
  --dataset-manifest ../Data/batch3_training/sft-v1.manifest.json \
  --gate-a ../Data/gates/gate_a.json --gate-b ../Data/gates/gate_b.json \
  --module-audit ../Data/batch3_training/module_audit.json \
  --out ../Data/batch3_training/sft-27b-formal-v1
```

验收：先过加载/forward/backward/optimizer/保存重载/50–100 micro-batch 压力测试；记录峰值显存、tokens/s、CU。

#### 4.10.5 P6：Base vs Adapter 评测

```bash
python scripts/sample_trajectories.py \
  --model Qwen/Qwen3.5-27B --adapter ../Data/batch3_training/sft-27b-formal-v1 \
  --splits dev,validation,generalization --attempts 3 \
  --out ../Data/batch3_eval/eval-27b-adapter-v1
```

Base 用同一命令去掉 `--adapter`；9B 用同一命令换模型/Adapter（E3 必须跑）。`--attempts 3` 才能算 pass@k；核心 Base/Adapter 配对不得低于 3 trials。验收：同任务/同解码；分 family；安全失败；badcase；报告模板完整。

#### 4.10.6 阶段验收清单

| 阶段 | 必须通过 |
|---|---|
| P0 | 模型 ID/revision/template 固定；旧 Qwen2.5 引用清理；依赖可复现 |
| P1 | 真实轨迹 + 成功率统计；无 dry-run 冒充 |
| P2 | Gate A：双人 ≥90%、kappa、仲裁 |
| P3 | SFT JSONL 可审计；只含 train；300–500 或 PST ≤50 |
| P4 | 9B adapter 加载 + 评测闭环 |
| P5 | 27B 模块审计 + 压力测试 + 完整日志 + CU 记录 |
| P6 | Base/Adapter 独立评测 + 失败分析 |
| P7 | README/Adapter/配置/报告/复现说明齐全 |

### 4.11 实验矩阵与优先级

| ID | 模型 | 训练 | 数据 | 评测 | 门禁 |
|---|---|---|---|---|---|
| E0a | Qwen3.5-9B | 无（base） | — | dev/validation/generalization | 无 |
| E0b | Qwen3.5-27B | 无（base） | — | 同 E0a | 无 |
| E1 | Qwen3.5-9B | PST ≤100 micro-batch | train reference/smoke 约 12 条 | 不跑正式 eval | 无（工程） |
| E2 | Qwen3.5-27B | PST ≤100 micro-batch | 同 E1 | 不跑正式 eval | 27B 模块审计 + 训练阶梯 |
| E3 | Qwen3.5-9B | Formal SFT | 300–500 条 Gate B 准入轨迹 | Base vs Adapter | Gate A+B |
| E4 | Qwen3.5-27B | Formal SFT | 300–500 条 Gate B 准入轨迹 | Base vs Adapter | Gate A+B + 27B 模块审计/阶梯 |
| E5 | Qwen3.8-27B | 可选 Formal/扩展 | 同 E4 | 同 E4 | Gate A+B + 27B 模块审计/阶梯 |
| E6 | Qwen3.5-9B | DPO（可选） | pass/fail 偏好对 | Base/SFT/DPO | Gate A+B + CU |

优先级：

1. E0a/E0b：先有 base 基线；
2. E1/E2：工程管线；
3. E3（9B 正式）是保底主结果；E4（27B）是条件加分（都需 Gate A+B）；
4. E5：代际扩展；
5. E6：DPO，只有 CU/时间有剩余才做。

## 5. 独立子模块：LLM Evaluation Benchmark（保留 v2.0 第 5 章）

保留：

- Task Registry、Split Manager、Harness、Deterministic Grader、Semantic Rubric（后续）、Trial Aggregator、Cost/Latency、Regression Gate；
- 报告结构：实验 ID、Git commit、模型 revision、数据版本、split、n、trial、分 family、Pass@k、安全失败、badcase、局限；
- 避免虚假高分：隐藏集不调 Prompt；按模板族隔离；报告 n 与 trial；格式合法不等于任务成功；LLM Judge 不替代人工。

本次补充：

- dev/validation/generalization/private 用途分离；
- template group cluster bootstrap；
- Base/Adapter 配对比较；
- 安全失败硬门禁。

## 6. 后训练技术路线（修订 v2.0 第 6 章）

| 技术 | 定位 | 第一轮 |
|---|---|---|
| SFT + LoRA/QLoRA | 核心训练技术 | 必做（Formal 需 Gate A/B） |
| DPO | 偏好优化扩展 | 条件满足才做 |
| GRPO/RLVR | 研究/后续 | 暂缓 |
| 推理优化 | 应用工程能力 | 保留基础 |

- 不为了简历写 DPO 而硬造偏好对；
- GRPO 需要可信 Verifier、成功率方差、CU；当前暂缓；
- 研究目标：通过 SFT/QLoRA 让开源模型更可靠地完成工具调用任务，并用独立 Benchmark 评估适配效果。

## 7. Industrial Vision Lab（保留 v2.0 第 7 章）

- VisA / MVTec AD、PatchCore/EfficientAD、误检漏检、阈值、部署；
- 不与 LLM 主项目争 GPU；P5/P6 之后启动（v2.0 的 M5 对应此阶段）。

## 8. MiniGPT（保留 v2.0 第 8 章）

- 1M–10M 参数教学模型；从零训练、tokenizer、训练曲线、技术报告；
- 不抢主项目资源；每周 ≤3 小时。

## 9. GPU、Colab 与本地资源（替换 v2.0 第 9 章）

- 本地 RTX 3050 Laptop 4GB：代码、数据、Verifier、轻量测试；不训练。
- Colab Pro：199 CU；L4 24GB / A100 40GB 可用但不保证；A100 80GB 可选；H100/G4 需 Pro+。
- 训练全部云端；数据/代码在本地或 Drive；大权重不反复下载到本地。
- 每次运行前 `nvidia-smi`，记录 GPU、显存、CUDA、PyTorch、磁盘。
- 训练日志、adapter、config、CU 记录全部外置保存。

## 10. UI/UX（保留 v2.0 第 10 章）

- 训练/评测界面后续更新模型名、数据版本、Adapter 状态；
- 不在第一轮阻塞训练。

## 11. GitHub、Hugging Face 与发布（保留 v2.0 第 11 章）

- GitHub：代码、配置、报告、复现说明；
- HF：Adapter + Model Card（只在 Gate A/B 通过后发布正式模型）；
- 数据集：v0.4 公开 260 条 + 私有哈希承诺；HF 发布仍待人工门禁；
- 不发布未审核的 Adapter 作为“能力提升”模型。

## 12. 里程碑与验收门禁（修订 v2.0 第 12 章）

| 阶段 | 工作 | 通过标准 |
|---|---|---|
| P0 | 修订文档、模型 ID、依赖版本、CU 记录 | 环境可复现 |
| P1 | 9B 真实采样 | 真实轨迹 + 成功率统计 |
| P2 | M1 人工审核 | 原 v2.0 门禁（双人 ≥90%、kappa、仲裁） |
| P3 | 数据 Builder | 可审计 SFT JSONL（Formal 300–500 条；PST ≤50 条） |
| P4 | 9B PST/Formal SFT（Formal 需 Gate A+B） | Adapter 加载、评测闭环 |
| P5 | 27B PST/Formal SFT（Formal 需 Gate A+B；先过模块审计/阶梯） | A100 通过，完整日志 |
| P6 | Base vs Adapter | 独立评测 + 失败分析 |
| P7 | 发布 | README、Adapter、配置、报告、复现 |

- 不用 W1–W6 硬期限；按门禁推进。
- P2 与 P3/P4 可并行：P2 未关闭不阻塞 PST，但阻塞 Formal SFT。
- 每天 1–2 小时；长任务云端无人值守。

## 13. 风险与质量标准（补充 v2.0 第 13 章）

| 风险 | 影响 | 缓解 |
|---|---|---|
| 数据不足/重复 | 过拟合、模板泄漏 | 300–500 条、任务覆盖、去重、5 条/任务上限 |
| 27B OOM | 训练中断 | seq1024/r8 起步、压力测试、回退 9B |
| CU 超支 | 评测做不完 | 预算优先级、预留 30–40、砍 DPO/GRPO |
| 代际混杂 | 结果不可解释 | 主对照用 Qwen3.5-9B/27B；3.8-27B 只做扩展 |
| M1 未过 | 不能正式 SFT | PST 限定；Formal 等 Gate A/B |
| 工具模板/thinking | 不调工具 | 按模型/模板选择并记录 thinking/non-thinking，不硬编码；Hermes 回退 |
| 评测污染 | 高分虚假 | split 用途分离、冻结、cluster bootstrap |
| 只报成功 | 不可信 | 负结果、安全失败、badcase 全部保存 |

**核心原则：训练是否成功，由独立评测决定，不由 loss 下降决定。**

## 14. 参考资料（更新 v2.0 第 14 章）

- Qwen3.5-27B 模型卡（Apache 2.0，27.8B dense，BF16 ~55.6GB）：https://huggingface.co/Qwen/Qwen3.5-27B
- Qwen3.5-27B LoRA 模块讨论（含 GDN target_modules）：https://huggingface.co/Qwen/Qwen3.5-27B/discussions/26
- Qwen3.5/3.6/3.8 ms-swift 最佳实践：https://github.com/modelscope/ms-swift/blob/main/docs/source_en/BestPractices/Qwen3_8-Best-Practice.md
- ms-swift Qwen3.5 Best Practices（all-linear、GDN packing 限制）：https://swift.readthedocs.io/en/v4.5/BestPractices/Qwen3_8-Best-Practice.html
- Qwen3.8 官方仓库：https://github.com/QwenLM/Qwen3.8
- QLoRA 论文：https://arxiv.org/abs/2305.14314
- TRL SFTTrainer（assistant-only loss / completion mask）：https://huggingface.co/docs/trl/sft_trainer
- Colab GPU/费率：https://fastero.com/blog/google-colab-gpu；https://mccormickml.com/2024/04/23/colab-gpus-features-and-pricing/
- 中国 AI 招聘/学历数据：猎聘、科锐、脉脉、智联（详见 `00_执行计划/`）。

## 附录 A：对抗性评审记录（ChatGPT v3.2/v3.3 vs 本计划）

### A.1 完全同意的点

1. **主对照改为同代 Qwen3.5-9B + Qwen3.5-27B**；Qwen3.8-27B 作为后续扩展。理由：减少“规模 vs 代际”混杂；两者 Apache 2.0、同架构。
2. **数据目标 300–500 条**，不追 1500；5 条/任务上限意味着 60 任务最多 300，要 500 必须扩 train 任务。
3. **27B 首次配置保守**：seq1024、rank8、NF4+Double Quant、BF16、8-bit AdamW、grad checkpoint、1 epoch、lr 5e-5；先过模块审计（§4.4.2.1）+ 加载/forward/backward/optimizer/保存重载/50–100 micro-batch 压力测试。
4. **ms-swift 优先**：官方支持 Qwen3.5/3.6/3.8、QLoRA/SFT/DPO；Dense 用 transformers/ms-swift；不要自维护底层。
5. **Split 用途分离**：dev 调试、validation 选型、generalization 冻结后泛化、private 最终回放；不能把 200 条混成一个“独立”总分。
6. **统计补充**：template group cluster bootstrap、Pass@k 明确 k/Trial、Base/Adapter 配对、安全失败硬门禁。
7. **M1 门禁不能绕过**：不用“engineering pilot”名义做正式 SFT/能力声明。
8. **投递面优先级**：AI 应用/Agent → 模型适配 → 评测 → FDE；技术主线仍是适配+评测。
9. **执行改为 P0–P7 门禁**，不用 W1–W6 硬期限。
10. **thinking 配置按模型/模板**，不硬编码一个开关；Qwen3.8 用 `qwen3_8` 模板。
11. **数据 provenance**：teacher_model/revision、sampling_config、verifier_version、review_status。
12. **SFT+DPO 足够支撑“模型适配”作品集，不够包装成 GRPO/RLVR 研究人员**。

### A.2 我提出修正/异议的点

#### 异议 1：M1 未过时，“Pipeline Smoke Test”可以存在，但不能叫正式 SFT

- ChatGPT 原文：M1 未关闭时，正式 SFT 不建议；允许“少量人工确认的样本测试训练脚本”。
- 我的修正：把“Pipeline Smoke Test（PST）”写成独立类别：
  - 第一轮默认只用 train split 的 reference/smoke 轨迹（约 12 条）；人工样本需明确审核者/标准/哈希，不作为第一轮默认；
  - ≤50 条轨迹、≤100 micro-batch 训练、不跑正式 200 eval、不报告能力结论；
  - 输出标 `kind=pipeline-smoke`；
  - 不进简历/README 作为训练成果；
  - 仅用于验证数据格式、loss mask、adapter 加载、评测脚本。
- 理由：用户需要验证 27B 训练链路；PST 是工程测试，不是能力证据。这样既不绕过 Gate A/B，也不把项目卡死在“连脚本都不能跑”。
- **仍需用户拍板**：如果连 PST 都不接受，项目停在推理/评测，不做任何训练。

#### 异议 2：训练数据人工审核不是 100%，原计划是抽检 ≥10%

- ChatGPT 原文：27B 正式训练建议至少 300 条“通过 Verifier、人工审核、去重”的样本。
- 我的修正：原 v2.0 数据计划写的是 **SFT 轨迹抽检 ≥10%，每周至少 20 条**，不是 300 条逐条审核。300 条全审对个人不可行。
- 建议 Gate B：300 条 Verifier passed + 去重 + 任务覆盖 + **抽检 ≥30 条**（500 条至少 50 条）；记录 reviewer/日期/结论；未审核标 `review_status=unreviewed`。
- 如果 ChatGPT 坚持 300 条全审，需明确这是新增的更严要求，且用户必须找审核者。

#### 异议 3：Qwen3.8-27B 不应完全删除，但只做扩展

- ChatGPT 建议第一轮 Qwen3.5 同代对照，Qwen3.8-27B 作为后续扩展；我同意。
- 补充：Qwen3.8-27B 是当前最新开源 27B，若 CU/时间允许，做一组同规模代际对照，报告写“代际差异”；不影响主结论。

#### 异议 4：500–1500 不是第一轮硬指标，但也不要完全放弃

- ChatGPT 建议 300–500；我同意第一轮目标。
- 补充：500–1500 是后续扩数据目标；如果第一轮 27B 有信号，再扩 train 任务到 100 条、轨迹到 500+；不为了数字牺牲任务多样性。

### A.3 事实核验

- Qwen3.5-27B 存在，Apache 2.0，27.8B dense 多模态，BF16 ~55.6GB，262K context；Hugging Face 模型卡可查。
- ms-swift 官方文档支持 Qwen3.5/3.6/3.8，Qwen3.8 使用 `qwen3_8` 模板；Dense 用 transformers/ms-swift；QLoRA 支持 CUDA，不支持 Ascend NPU（我们用 CUDA）。
- Qwen3.8 官方开放权重：27B dense（Apache 2.0）、Flash-Next（社区许可）、2.4T-A95B（自定义许可）；无官方 2B/4B/9B。
- Colab Pro 费率是实测，不是官方承诺；GPU 型号不保证。
- **Qwen3.5 LoRA 模块**：官方讨论与社区配置建议覆盖 `in_proj_qkv/in_proj_z/in_proj_b/in_proj_a/out_proj`；ms-swift 官方 Dense SFT 用 `--target_modules all-linear`；GDN 的 packing/padding_free 支持随 ms-swift 版本/后端不同，以冻结版本实测为准，不用 packing 就用 `--group_by_length true`。

### A.4 v3.3 对 ChatGPT 审阅的采纳记录

**Tier 0 已采纳：**

1. 修正 Qwen3.5 LoRA target_modules，覆盖 GDN 投影；增加模块命中审计（§4.4.2.1）。
2. 新增 Canonical Trace Schema（§3.8.1）。
3. SFT JSONL 升级为 v2 数据契约，source_type/review_status 分离，补 verifier 证据/hash/长度/截断/去重字段（§4.3.4）。
4. Loss mask 规则与 token-level 测试/可视化（§4.3.5、§4.3.7）。
5. 截断策略改为优先完整丢弃，禁止任意截断工具调用链（§4.3.6）。
6. Gate B 增加 S0/S1/S2/S3 缺陷分级、S0 一票否决、分层抽检、扩抽/重建/再准入（§4.6.2）。
7. 27B 改为“条件主实验”，先过模块审计+训练阶梯；不通过退回 9B（§4.4.5）。
8. 训练步数矩阵、packing/group_by_length、真实 optimizer steps/tokens（§4.4.5.1）。

**Tier 1 已采纳：**

- split 按 template_group 互斥 + 近重复模板检查（§4.5.1）；
- generalization 冻结/访问规则（§4.5.1）；
- cluster bootstrap 以 group 为重采样单位，报告 cluster 数与局限（§4.5.3）；
- Base/Adapter task×seed 配对、≥3 trials、pass@k 定义（§4.5.3）；
- 采样预算单独核算、5 任务小测外推（§4.7）；
- Adapter 保存/重载/独立进程测试（§4.4.3、§3.8.5）。

**Tier 2 已采纳：**

- Experiment Registry/不可变数据快照/产物校验（§3.8.2–3.8.5）；
- 失败轨迹/badcase 归档（§4.5.4 报告模板）；
- token mask 可视化工具（§4.3.5）；
- 模型/Adapter/工具协议回归（§3.8.5）。

**保留的边界：**

- 27B 仍是条件主实验，不是“已证明可行”；
- PST 只用 reference/smoke，不做能力声明；
- 300–500 条是第一轮目标，不追 1500；
- M1 未过不做正式 SFT。

## 附录 B：待用户拍板

1. **M1 路径**：
   - A. 找两名独立审核者，关闭 Gate A，并通过 Gate B，做正式 SFT；
   - B. 不做正式 SFT，只做 PST + base/工程评测（不做 PST Adapter 能力比较），作品定位为“适配工程/评测”；
   - C. 修改门禁（不推荐，需文档化理由）。
2. **训练数据目标**：300 条（60 任务）还是 500 条（新建 8 个 group、发布 v0.5、扩到 100 任务）？
3. **是否做 Qwen3.8-27B 代际扩展**（同 27B 规模）？
4. **DPO 是否第一轮做**（建议不做，CU 留给 27B SFT+评测）。
5. **PST 数据**：第一轮默认用 train split 的 reference/smoke（约 12 条）；若要用其他样本，必须先定义审核者/标准/哈希并重新评估，不能默认放行。

## 附录 C：Tier 0/1/2 执行清单

### Tier 0（不改不进正式实验）

- [ ] Qwen3.5 LoRA target_modules 覆盖 GDN：`in_proj_qkv/in_proj_z/in_proj_b/in_proj_a/out_proj`；跑 `module_audit.json`，确认命中。
- [ ] 固定 model revision、模型类/Processor/`trust_remote_code`、tokenizer、chat template、ms-swift/transformers/peft/bitsandbytes/torch 版本、CUDA/driver。
- [ ] 建立 Canonical Trace Schema（事件、call_id、tool_call/tool_result、fault/permission、final_state、verifier）。
- [ ] SFT JSONL v2：schema_version、source_type/review_status 分离、verifier 证据、tool_schema/prompt hash、token/truncation/dedup。
- [ ] token-level loss mask 测试：assistant tool_call 参与、tool response 不参与、padding 不参与；可视化工具。
- [ ] 禁止任意截断工具调用链；超长优先完整丢弃，截断必须按消息边界并重跑校验。
- [ ] Gate B 缺陷分级 S0/S1/S2/S3、S0 一票否决、扩抽/剔除/再准入规则。
- [ ] 27B 改为条件主实验：模块审计+训练阶梯通过才正式训练；失败退 9B。
- [ ] 训练步数/optimizer steps/tokens 计划，不能只跑一个 epoch 归因。

### Tier 1（正式实验前）

- [ ] split 按 template_group 互斥；近重复模板检查；单元测试。
- [ ] generalization 冻结/访问/降级规则。
- [ ] cluster bootstrap 以 group 重采样；报告 cluster 数、B、seed、CI 局限。
- [ ] Base/Adapter task×seed 配对、≥3 trials、Pass@k 定义。
- [ ] 采样阶段 CU/token/工具调用单独核算；5 任务小测外推。
- [ ] Adapter 保存/重载/独立进程推理测试。

### Tier 2（质量提升）

- [ ] Experiment Registry（run_id、config/data hash、状态、失败原因）。
- [ ] Dataset Registry / 不可变快照 / 产物 checksum。
- [ ] badcase 结构化归档（task_id、失败层、证据、假设）。
- [ ] loss mask 可视化工具。
- [ ] 模型/Adapter/工具协议回归测试。

## 附录 D：给 ChatGPT 的审阅提示词

```text
请作为严格的 LLM 后训练/评测工程评审和招聘面试官，审阅这份《AI Forge 最终总方案 v3.3（r2）》。
背景更新：仓库已实现 Trace Validator、SFT Builder/Validator、逐层 LoRA 模块审计、Gate 强制的 QLoRA Trainer；230 个本地测试通过，dry-run 已验证 PST/Formal 门禁与数据链路。真实 GPU 训练、真实 9B/27B 轨迹、tokenizer mask 尚未跑。

重点检查：
1. Qwen3.5 LoRA target_modules 是否完整覆盖 GDN 投影；逐层 module audit（含梯度、vision 隔离、checkpoint 恢复）是否足够。
2. Canonical Trace Schema / SFT JSONL v2 / loss mask 规范是否能保证训练目标与推理协议一致；还缺哪些 token-level 验收。
3. 300–500 条数据、10% 分层抽检、S0/S1/S2/S3 缺陷分级是否构成完整的 Gate B；rule of three 的局限是否处理。
4. 27B QLoRA 在 A100 40GB 的保守配置、训练阶梯、step/token 计划是否现实；失败回退是否清楚。
5. split 按 template group 互斥、generalization 冻结、cluster bootstrap、task×seed 配对、预注册终点是否足够。
6. M1 未过时 PST 的边界是否合理；Trainer 的 Gate A/B attestation 强制是否还有绕过空间。
7. 架构图/数据契约/Experiment Registry/Artifact Validator/Trace Validator/Gate Policy Engine 是否还有缺口。
8. Trainer 选择 transformers+peft 而不是 ms-swift，是否可接受？如果不可接受，最小改动是什么。
9. 9B 必须 L4 24GB、27B 40GB QLoRA 边际、80GB bf16 LoRA 更稳——这个硬件决策是否合理？第一轮先跑哪个？
10. 以当前“脚本已实现、真实 GPU 未跑”的状态，是否批准进入 9B PST/真实 GPU 验证？如果不批准，先补哪 3 件事。
11. 这个计划最大的失败模式是什么；如果只能保留一个结果，应该砍什么。

请逐条给出“同意/不同意 + 理由 + 必须补的执行细节”；同意的点也请明确说“同意”。不要客气。
```

## 附录 E：第二轮 GPT 评审回应（v3.3-r2）

### 已接受的 P0（直接改进文档/契约）

1. **SFT JSONL tool_call id**：示例补 `id`，并与 `tool_call_id` 一一对应；缺失视为 S2。
2. **Module audit 逐层化**：按 GDN/attention/MLP 逐层核验完整路径、视觉塔隔离、每族梯度非零、checkpoint 恢复。
3. **Trace Schema 补字段**：`seq/ts_ms/pre_state_hash/post_state_hash/invocation_id/retry_of/termination_reason/side_effects/verifier_evidence`。
4. **Trace Validator / Gate Policy Engine**：独立组件与状态机，见 §3.8.6–3.8.7。
5. **Gate B 全量扫描 + 扩抽算法**：S0/S2 全量自动检查；S1 按 20%→50%→全检；抽样单位含 trace/task/group/高风险事件。
6. **Trainer 程序化门禁**：PST/Formal 启动断言，Gate A/B attestation 缺失即拒绝运行（§4.6.5）。
7. **Loss mask 验收**：补协议回放、多 tool call/并行/thinking/EOS/truncation/padding 边界测试。
8. **统计预注册**：Primary/Safety/Secondary/Exploratory；group 原始结果、leave-one-group-out、多重比较限制。
9. **预算三层**：最终评测不可动用；9B 核心闭环；27B 条件预算。
10. **9B 保底**：只保一个结果时保 9B 完整 Formal 闭环，27B 是条件加分。

### 保留/修正的意见

- ms-swift 的 GDN packing 支持**随版本/后端不同**，不能写成绝对“不支持”；文档改为“冻结版本实测，packed/unpacked 两条都测”。
- 27B 仍为**条件主实验**，不是“已批准”；40GB QLoRA 边际、80GB bf16 LoRA 更稳。
- PST 仍只用 reference/smoke，不做能力声明；PST Adapter 不得作为正式训练初始化，除非单独登记并解释。
- 不写 v3.4/v3.5；本轮为 v3.3-r2 原文件修补。

### 下一步（不再扩计划）

按顺序实现并跑通：

1. ✅ `audit_lora_modules.py`（逐层模块审计；真实梯度/checkpoint 恢复需 GPU）；
2. ✅ Canonical Trace Validator（`validate_traces.py`）；
3. ✅ `build_sft_dataset.py` + `validate_sft_dataset.py`（schema/call_id/mask/协议回放；tokenizer mask 需云端）；
4. 待做：9B PST → Gate A/B → 9B Formal SFT → Base/Adapter 评测；
5. 待做：只有 9B 闭环完成、CU 有余，才启动 27B 压力测试。

