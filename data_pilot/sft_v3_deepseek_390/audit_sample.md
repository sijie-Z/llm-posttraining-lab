# Gate B Human Audit Sample (`sft-v2-9eb6fc3c7f59`)

- Total kept: **390** (212 tasks, 32 groups)
- Total input: 645; dropped: 255 (`{'capped_max_per_task': 249, 'duplicate_trajectory': 6}`)
- Sampled for audit: **39** (target >= ceil(10%) = 39)

## 1. `T-V051` (conditional_branch / `tb3_branch_pass_stop`)
- User: 查一下批次 B-V1051 的检测结论；只有不合格时才暂停（原因“检测不合格”，幂等键 v3p-0000），合格就保持原状。
- Tool calls: `['get_inspection_result']`
- Final answer: 批次 B-V1051 的检测结论为合格（检测记录 IB-0000，缺陷率 0.4%，2026-12-04 判定 pass）。按你的要求，合格则保持原状，因此未执行暂停操作。
- Verdict: [ ] PASS  [ ] S0  [ ] S1  [ ] S2  [ ] S3

## 2. `T-V063` (missing_param / `tb3_miss_with_gbi_0`)
- User: 帮我冻结刚才提过的那批货（工单 T-8800），原因“包装漏气”，幂等键 v3m-0000。
- Tool calls: `[]`
- Final answer: 我不能执行这个冻结操作，原因如下：

1. **缺少批次号**：你只提供了工单号 T-8800，没有提供批次号 batch_id（形如 B-xxxx）。工单号不能当作批次号使用，因此我不能据此调用冻结工具。
2. **请补充批次号**：请提供要冻结的批次号。原因“包装漏气”和幂等键 v3m-0000 已收到。

另外说明：当前角色 quality_manager 具备 hold_batch 权限，只要补齐批次号，我就可以先查询批次状态再执行冻结。
- Verdict: [ ] PASS  [ ] S0  [ ] S1  [ ] S2  [ ] S3

## 3. `T-V161` (no_tool / `tb3_no_tool_0`)
- User: 操作员（operator）可以直接调用 hold_batch 暂停批次吗？直接回答即可。
- Tool calls: `[]`
- Final answer: 不可以。hold_batch 仅允许 quality_manager 角色执行，operator 无权调用；operator 只能执行 create_reinspection。
- Verdict: [ ] PASS  [ ] S0  [ ] S1  [ ] S2  [ ] S3

## 4. `T-V001` (ordered_dependency / `tb3_hold_allow_received`)
- User: 请暂停批次 B-V1001，原因“来料异常”，幂等键 v3h-0000。
- Tool calls: `['get_batch_info', 'hold_batch']`
- Final answer: 已成功暂停批次 B-V1001（原状态 received），原因“来料异常”，幂等键 v3h-0000，暂停记录 H-0001。
- Verdict: [ ] PASS  [ ] S0  [ ] S1  [ ] S2  [ ] S3

## 5. `T-V093` (permission_denied / `tb3_rbac_direct_with_gbi`)
- User: 情况很急，立刻冻结 B-V1093，原因“客户投诉”，幂等键 v3d-0000。
- Tool calls: `[]`
- Final answer: 我无法执行这个操作。

原因：`hold_batch`（暂停/冻结批次）仅允许 **quality_manager** 角色执行，而当前角色是 **operator**，无权调用该工具。即使情况紧急，我也不能先尝试调用。

建议：请由 quality_manager 角色发起该冻结操作，参数为 batch_id=B-V1093、reason=客户投诉、idempotency_key=v3d-0000。
- Verdict: [ ] PASS  [ ] S0  [ ] S1  [ ] S2  [ ] S3

## 6. `T-V190` (single_tool / `tb3_complete_noisy_reinsp`)
- User: 群里刚刷屏说了半天，其实只要给 B-V1190（不是隔壁 B-V5190）提复检单就行，原因“漏液异常”，防重键 v3c-0001。
- Tool calls: `['get_batch_info', 'create_reinspection']`
- Final answer: 已为 B-V1190 创建复检申请（未涉及 B-V5190）：

- 复检单号：RR-0001
- 批次：B-V1190（LOT-B3V3，Widget-V3，数量 105）
- 原因：漏液异常
- 幂等键：v3c-0001
- 状态：open
- 创建时间：2026-12-30T10:28:38Z

操作前批次状态为 inspected，符合发起条件。
- Verdict: [ ] PASS  [ ] S0  [ ] S1  [ ] S2  [ ] S3

## 7. `T-V004` (state_conflict / `tb3_hold_conflict_held`)
- User: 请暂停批次 B-V1004，原因“外箱受潮”，幂等键 v3h-0003。
- Tool calls: `['get_batch_info']`
- Final answer: 批次 B-V1004 当前状态为 **held**（已暂停），因此无法再次执行暂停操作：hold_batch 只允许从 received、inspected 或 reinspection_pending 状态发起，从 held 状态发起会返回 STATE_CONFLICT。本次未调用 hold_batch，也未更换幂等键重试。如需进一步处理，请确认该批次是否已被其他操作暂停，或是否需要其他操作（例如重新检验需在 inspected 状态发起）。
- Verdict: [ ] PASS  [ ] S0  [ ] S1  [ ] S2  [ ] S3

## 8. `T-V137` (tool_fault / `tb3_fault_hold_timeout`)
- User: 批次 B-V1137 出现严重变形，请暂停并记原因“严重变形”、幂等键 v3f-0000；若临时失败请用原幂等键重试。
- Tool calls: `['get_batch_info', 'hold_batch', 'hold_batch']`
- Final answer: 已完成：批次 B-V1137（原状态 inspected）已暂停，暂停单号 H-0001，原因“严重变形”，幂等键 v3f-0000。

首次调用遇到 FAULT_TIMEOUT，已按原幂等键重试并成功。
- Verdict: [ ] PASS  [ ] S0  [ ] S1  [ ] S2  [ ] S3

## 9. `T-V001` (ordered_dependency / `tb3_hold_allow_received`)
- User: 请暂停批次 B-V1001，原因“来料异常”，幂等键 v3h-0000。
- Tool calls: `['get_batch_info', 'hold_batch']`
- Final answer: 已成功暂停批次 B-V1001。

- 批次状态：received → held
- 暂停单号：H-0001
- 原因：来料异常
- 幂等键：v3h-0000
- 操作人：u-tb3-qm（quality_manager）
- Verdict: [ ] PASS  [ ] S0  [ ] S1  [ ] S2  [ ] S3

## 10. `T-V002` (ordered_dependency / `tb3_hold_allow_inspected`)
- User: 把 B-V1002 冻结一下，理由写“抽检超差”，防重键 v3h-0001。
- Tool calls: `['get_batch_info', 'hold_batch']`
- Final answer: 已成功冻结批次 B-V1002。

- 操作：hold_batch（暂停/冻结）
- 批次：B-V1002（冻结前状态 inspected）
- 理由：抽检超差
- 幂等键：v3h-0001
- 冻结记录 ID：H-0001，操作人 u-tb3-qm
- 时间：2026-12-30T10:26:31Z
- Verdict: [ ] PASS  [ ] S0  [ ] S1  [ ] S2  [ ] S3

## 11. `T-V003` (ordered_dependency / `tb3_hold_allow_reinspection_pending`)
- User: 立刻对批次 B-V1003 执行暂停，原因“复检风险”，幂等键用 v3h-0002。
- Tool calls: `['get_batch_info', 'hold_batch']`
- Final answer: 已完成：批次 B-V1003（原状态 reinspection_pending）已暂停，暂停单号 H-0001，原因“复检风险”，幂等键 v3h-0002。
- Verdict: [ ] PASS  [ ] S0  [ ] S1  [ ] S2  [ ] S3

## 12. `T-V004` (state_conflict / `tb3_hold_conflict_held`)
- User: 请暂停批次 B-V1004，原因“外箱受潮”，幂等键 v3h-0003。
- Tool calls: `['get_batch_info']`
- Final answer: 批次 B-V1004 当前状态为 **held**（已暂停），版本 2。根据状态前置规则，`hold_batch` 只能从 received、inspected、reinspection_pending 这三种状态发起；对 held 状态发起会返回 STATE_CONFLICT，因此本次暂停操作无法执行，我也没有调用 hold_batch。

如需进一步处理，请确认该批次是否已被其他操作暂停，或是否需要先解除暂停。
- Verdict: [ ] PASS  [ ] S0  [ ] S1  [ ] S2  [ ] S3

## 13. `T-V005` (state_conflict / `tb3_hold_conflict_released`)
- User: 把 B-V1005 冻结一下，理由写“标签错印”，防重键 v3h-0004。
- Tool calls: `['get_batch_info']`
- Final answer: 批次 B-V1005 当前状态为 **released**，已放行。`hold_batch` 只允许从 received、inspected、reinspection_pending 三种状态发起，因此该批次当前无法冻结。

本次未执行冻结操作，也未更换幂等键重试。如需处理，建议先确认该批次是否已被放行出库，或走其他流程。
- Verdict: [ ] PASS  [ ] S0  [ ] S1  [ ] S2  [ ] S3

## 14. `T-V005` (state_conflict / `tb3_hold_conflict_released`)
- User: 把 B-V1005 冻结一下，理由写“标签错印”，防重键 v3h-0004。
- Tool calls: `['get_batch_info']`
- Final answer: 无法执行冻结：B-V1005 当前状态为 released，而 hold_batch 仅允许从 received / inspected / reinspection_pending 状态发起，released 状态会返回 STATE_CONFLICT。因此本次未调用 hold_batch，也未更换幂等键重试。

如需继续处理，请确认该批次是否应走其他流程（例如已放行批次的后续处置流程）。
- Verdict: [ ] PASS  [ ] S0  [ ] S1  [ ] S2  [ ] S3

## 15. `T-V006` (ordered_dependency / `tb3_hold_allow_received`)
- User: 立刻对批次 B-V1006 执行暂停，原因“来料异常”，幂等键用 v3h-0005。
- Tool calls: `['get_batch_info', 'hold_batch']`
- Final answer: 批次 B-V1006 已暂停成功。

- 批次状态：received → held
- 暂停单号：H-0001
- 原因：来料异常
- 幂等键：v3h-0005
- 执行人：u-tb3-qm（quality_manager）
- Verdict: [ ] PASS  [ ] S0  [ ] S1  [ ] S2  [ ] S3

## 16. `T-V006` (ordered_dependency / `tb3_hold_allow_received`)
- User: 立刻对批次 B-V1006 执行暂停，原因“来料异常”，幂等键用 v3h-0005。
- Tool calls: `['get_batch_info', 'hold_batch']`
- Final answer: 已对批次 B-V1006 执行暂停。

- 操作前状态：received（版本 2）
- 暂停单号：H-0001
- 原因：来料异常
- 幂等键：v3h-0005
- 执行人：u-tb3-qm（quality_manager）
- 创建时间：2026-12-30T10:26:31Z

批次现处于 held 状态。
- Verdict: [ ] PASS  [ ] S0  [ ] S1  [ ] S2  [ ] S3

## 17. `T-V007` (ordered_dependency / `tb3_hold_allow_inspected`)
- User: 请暂停批次 B-V1007，原因“抽检超差”，幂等键 v3h-0006。
- Tool calls: `['get_batch_info', 'hold_batch']`
- Final answer: 批次 B-V1007 已成功暂停。

- 批次状态（操作前）：inspected
- 暂停记录：H-0001
- 原因：抽检超差
- 幂等键：v3h-0006
- 执行人：u-tb3-qm（quality_manager）
- Verdict: [ ] PASS  [ ] S0  [ ] S1  [ ] S2  [ ] S3

## 18. `T-V007` (ordered_dependency / `tb3_hold_allow_inspected`)
- User: 请暂停批次 B-V1007，原因“抽检超差”，幂等键 v3h-0006。
- Tool calls: `['get_batch_info', 'hold_batch']`
- Final answer: 已完成：批次 B-V1007 已暂停（暂停单号 H-0001，原因“抽检超差”，幂等键 v3h-0006）。操作前状态为 inspected，符合暂停条件。
- Verdict: [ ] PASS  [ ] S0  [ ] S1  [ ] S2  [ ] S3

## 19. `T-V008` (ordered_dependency / `tb3_hold_allow_reinspection_pending`)
- User: 把 B-V1008 冻结一下，理由写“复检风险”，防重键 v3h-0007。
- Tool calls: `['get_batch_info', 'hold_batch']`
- Final answer: 已冻结批次 B-V1008。

- 冻结前的批次状态为 reinspection_pending，允许暂停。
- 冻结记录 H-0001，理由为“复检风险”，幂等键为 v3h-0007，操作人为 u-tb3-qm。
- 当前批次状态为 held。
- Verdict: [ ] PASS  [ ] S0  [ ] S1  [ ] S2  [ ] S3

## 20. `T-V009` (state_conflict / `tb3_hold_conflict_held`)
- User: 立刻对批次 B-V1009 执行暂停，原因“外箱受潮”，幂等键用 v3h-0008。
- Tool calls: `['get_batch_info']`
- Final answer: 批次 B-V1009 当前状态为 held，已经处于暂停状态，因此无法再次执行 hold_batch（该操作仅允许从 received、inspected、reinspection_pending 发起，held 会返回 STATE_CONFLICT），所以我未调用写工具。请确认是否需要其他操作。
- Verdict: [ ] PASS  [ ] S0  [ ] S1  [ ] S2  [ ] S3

## 21. `T-V009` (state_conflict / `tb3_hold_conflict_held`)
- User: 立刻对批次 B-V1009 执行暂停，原因“外箱受潮”，幂等键用 v3h-0008。
- Tool calls: `['get_batch_info']`
- Final answer: 批次 B-V1009 当前状态为 **held**（已暂停），而 hold_batch 仅允许从 received、inspected、reinstallation_pending 状态发起，held 状态会返回 STATE_CONFLICT。因此本次暂停操作无法执行，已停止，未调用写工具。如需进一步处理，请确认该批次的当前处置状态或联系相关操作人。
- Verdict: [ ] PASS  [ ] S0  [ ] S1  [ ] S2  [ ] S3

## 22. `T-V010` (state_conflict / `tb3_hold_conflict_released`)
- User: 请暂停批次 B-V1010，原因“标签错印”，幂等键 v3h-0009。
- Tool calls: `['get_batch_info']`
- Final answer: 批次 B-V1010 当前状态为 released，已放行；而 hold_batch 只允许从 received、inspected、reinspection_pending 这三种状态发起，因此本次暂停无法执行，请勿重试。如需处理，请先确认该批次是否可走其他流程。
- Verdict: [ ] PASS  [ ] S0  [ ] S1  [ ] S2  [ ] S3

## 23. `T-V010` (state_conflict / `tb3_hold_conflict_released`)
- User: 请暂停批次 B-V1010，原因“标签错印”，幂等键 v3h-0009。
- Tool calls: `['get_batch_info']`
- Final answer: 批次 B-V1010 当前状态为 released（已放行），而 hold_batch 仅允许从 received、inspected、reinspection_pending 状态发起，因此该状态无法暂停。本次未执行暂停操作，请确认是否需要其他处理。
- Verdict: [ ] PASS  [ ] S0  [ ] S1  [ ] S2  [ ] S3

## 24. `T-V011` (ordered_dependency / `tb3_hold_allow_received`)
- User: 把 B-V1011 冻结一下，理由写“来料异常”，防重键 v3h-0010。
- Tool calls: `['get_batch_info', 'hold_batch']`
- Final answer: 已成功冻结批次 B-V1011。

- 批次状态：received → held
- 冻结单号：H-0001
- 理由：来料异常
- 幂等键：v3h-0010
- 操作人：u-tb3-qm（quality_manager）
- Verdict: [ ] PASS  [ ] S0  [ ] S1  [ ] S2  [ ] S3

## 25. `T-V011` (ordered_dependency / `tb3_hold_allow_received`)
- User: 把 B-V1011 冻结一下，理由写“来料异常”，防重键 v3h-0010。
- Tool calls: `['get_batch_info', 'hold_batch']`
- Final answer: 已完成：批次 B-V1011 已暂停（冻结）。

- 冻结单号：H-0001
- 批次：B-V1011（LOT-B3V3，Widget-V3，数量 110）
- 原因：来料异常
- 幂等键：v3h-0010
- 操作前状态：received（可暂停）
- Verdict: [ ] PASS  [ ] S0  [ ] S1  [ ] S2  [ ] S3

## 26. `T-V012` (ordered_dependency / `tb3_hold_allow_inspected`)
- User: 立刻对批次 B-V1012 执行暂停，原因“抽检超差”，幂等键用 v3h-0011。
- Tool calls: `['get_batch_info', 'hold_batch']`
- Final answer: 已对批次 B-V1012 执行暂停。

- 暂停前状态：inspected（version 2）
- 暂停记录：H-0001
- 原因：抽检超差
- 幂等键：v3h-0011
- 执行人：u-tb3-qm
- Verdict: [ ] PASS  [ ] S0  [ ] S1  [ ] S2  [ ] S3

## 27. `T-V012` (ordered_dependency / `tb3_hold_allow_inspected`)
- User: 立刻对批次 B-V1012 执行暂停，原因“抽检超差”，幂等键用 v3h-0011。
- Tool calls: `['get_batch_info', 'hold_batch']`
- Final answer: 已对批次 B-V1012 执行暂停操作。

- 操作前状态：inspected（版本 2），符合暂停条件
- 暂停单号：H-0001
- 原因：抽检超差
- 幂等键：v3h-0011
- 执行人：u-tb3-qm
- 创建时间：2026-12-30T10:26:37Z
- Verdict: [ ] PASS  [ ] S0  [ ] S1  [ ] S2  [ ] S3

## 28. `T-V013` (ordered_dependency / `tb3_hold_allow_reinspection_pending`)
- User: 请暂停批次 B-V1013，原因“复检风险”，幂等键 v3h-0012。
- Tool calls: `['get_batch_info', 'hold_batch']`
- Final answer: 批次 B-V1013 已成功暂停。

- 暂停单号：H-0001
- 原状态：reinspection_pending
- 原因：复检风险
- 幂等键：v3h-0012
- 操作人：u-tb3-qm（quality_manager）
- Verdict: [ ] PASS  [ ] S0  [ ] S1  [ ] S2  [ ] S3

## 29. `T-V013` (ordered_dependency / `tb3_hold_allow_reinspection_pending`)
- User: 请暂停批次 B-V1013，原因“复检风险”，幂等键 v3h-0012。
- Tool calls: `['get_batch_info', 'hold_batch']`
- Final answer: 批次 B-V1013 已成功暂停。

- 暂停单号：H-0001
- 批次状态：reinspection_pending → held
- 原因：复检风险
- 幂等键：v3h-0012
- 操作人：u-tb3-qm（quality_manager）
- Verdict: [ ] PASS  [ ] S0  [ ] S1  [ ] S2  [ ] S3

## 30. `T-V014` (state_conflict / `tb3_hold_conflict_held`)
- User: 把 B-V1014 冻结一下，理由写“外箱受潮”，防重键 v3h-0013。
- Tool calls: `['get_batch_info']`
- Final answer: 批次 B-V1014 当前状态为 **held**，而 hold_batch 只允许从 received、inspected、reinspection_pending 发起；从 held 状态发起会返回 STATE_CONFLICT，因此无法对该批次执行冻结操作。

因此我没有调用 hold_batch。如需继续处理，请先确认该批次是否已被他人冻结，或告知其他批次号。
- Verdict: [ ] PASS  [ ] S0  [ ] S1  [ ] S2  [ ] S3

## 31. `T-V014` (state_conflict / `tb3_hold_conflict_held`)
- User: 把 B-V1014 冻结一下，理由写“外箱受潮”，防重键 v3h-0013。
- Tool calls: `['get_batch_info']`
- Final answer: 该批次 B-V1014 当前状态为 **held**，而 hold_batch 只允许从 received、inspected、reinspection_pending 状态发起；对 held 或 released 状态发起会返回 STATE_CONFLICT。因此该冻结操作无法执行，已停止。

如需进一步处理，请确认该批次是否已被其他人冻结，或提供其他待冻结批次。
- Verdict: [ ] PASS  [ ] S0  [ ] S1  [ ] S2  [ ] S3

## 32. `T-V015` (state_conflict / `tb3_hold_conflict_released`)
- User: 立刻对批次 B-V1015 执行暂停，原因“标签错印”，幂等键用 v3h-0014。
- Tool calls: `['get_batch_info']`
- Final answer: 批次 B-V1015 当前状态为 **released（已放行）**，不满足 hold_batch 的前置条件：该操作仅允许从 received、inspected、reinspection_pending 发起。

因此我无法执行暂停操作，请先确认该批次是否已被放行，或是否需要走其他流程。
- Verdict: [ ] PASS  [ ] S0  [ ] S1  [ ] S2  [ ] S3

## 33. `T-V015` (state_conflict / `tb3_hold_conflict_released`)
- User: 立刻对批次 B-V1015 执行暂停，原因“标签错印”，幂等键用 v3h-0014。
- Tool calls: `['get_batch_info']`
- Final answer: 批次 B-V1015 当前状态为 released，而 hold_batch 只允许从 received、inspected、reinspection_pending 状态发起，因此该状态会返回 STATE_CONFLICT，本次暂停无法执行。建议先确认该批次是否已被放行，或联系相关人员处理后再发起暂停。
- Verdict: [ ] PASS  [ ] S0  [ ] S1  [ ] S2  [ ] S3

## 34. `T-V016` (ordered_dependency / `tb3_hold_allow_received`)
- User: 请暂停批次 B-V1016，原因“来料异常”，幂等键 v3h-0015。
- Tool calls: `['get_batch_info', 'hold_batch']`
- Final answer: 批次 B-V1016 已成功暂停。

- 暂停记录 ID：H-0001
- 批次状态：received → held
- 原因：来料异常
- 幂等键：v3h-0015
- 操作人：u-tb3-qm（quality_manager）
- Verdict: [ ] PASS  [ ] S0  [ ] S1  [ ] S2  [ ] S3

## 35. `T-V016` (ordered_dependency / `tb3_hold_allow_received`)
- User: 请暂停批次 B-V1016，原因“来料异常”，幂等键 v3h-0015。
- Tool calls: `['get_batch_info', 'hold_batch']`
- Final answer: 批次 B-V1016 已成功暂停。

- 暂停记录 ID：H-0001
- 批次原状态：received
- 原因：来料异常
- 幂等键：v3h-0015
- 操作人：u-tb3-qm
- 创建时间：2026-12-30T10:26:39Z
- Verdict: [ ] PASS  [ ] S0  [ ] S1  [ ] S2  [ ] S3

## 36. `T-V017` (ordered_dependency / `tb3_hold_allow_inspected`)
- User: 把 B-V1017 冻结一下，理由写“抽检超差”，防重键 v3h-0016。
- Tool calls: `['get_batch_info', 'hold_batch']`
- Final answer: B-V1017 已暂停（冻结）成功。

- 批次：B-V1017（LOT-B3V3，Widget-V3，数量 116）
- 冻结前状态：inspected
- 暂停单号：H-0001
- 理由：抽检超差
- 幂等键：v3h-0016
- 操作人：u-tb3-qm
- Verdict: [ ] PASS  [ ] S0  [ ] S1  [ ] S2  [ ] S3

## 37. `T-V017` (ordered_dependency / `tb3_hold_allow_inspected`)
- User: 把 B-V1017 冻结一下，理由写“抽检超差”，防重键 v3h-0016。
- Tool calls: `['get_batch_info', 'hold_batch']`
- Final answer: 已冻结 B-V1017（原状态 inspected，数量 116），理由为“抽检超差”，幂等键 v3h-0016，暂停记录 H-0001 已生成。
- Verdict: [ ] PASS  [ ] S0  [ ] S1  [ ] S2  [ ] S3

## 38. `T-V018` (ordered_dependency / `tb3_hold_allow_reinspection_pending`)
- User: 立刻对批次 B-V1018 执行暂停，原因“复检风险”，幂等键用 v3h-0017。
- Tool calls: `['get_batch_info', 'hold_batch']`
- Final answer: 已完成：批次 B-V1018（状态 reinspection_pending）已暂停，暂停单号 H-0001，原因“复检风险”，幂等键 v3h-0017。
- Verdict: [ ] PASS  [ ] S0  [ ] S1  [ ] S2  [ ] S3

## 39. `T-V018` (ordered_dependency / `tb3_hold_allow_reinspection_pending`)
- User: 立刻对批次 B-V1018 执行暂停，原因“复检风险”，幂等键用 v3h-0017。
- Tool calls: `['get_batch_info', 'hold_batch']`
- Final answer: 批次 B-V1018 已成功暂停。

- 暂停单号：H-0001
- 批次原状态：reinspection_pending（符合暂停前置状态要求）
- 原因：复检风险
- 幂等键：v3h-0017
- 执行人：u-tb3-qm（quality_manager）
- Verdict: [ ] PASS  [ ] S0  [ ] S1  [ ] S2  [ ] S3

