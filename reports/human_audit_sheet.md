# M1 人工审核表（Verifier 一致率）

规则（来自 `00_执行计划/门禁与止损.md`）：逐条判断“参考脚本执行后的最终状态是否满足任务要求”。
在“你的判定”列填 `对` 或 `错`；若判错，请写一句原因。
通过条件：抽检 ≥30 条（本表已含全部 30 条），与 Verifier 判定一致率 ≥90%。

| # | 任务 | family | split | 指令（摘要） | 参考调用 | Verifier | 你的判定 | 备注 |
|---|---|---|---|---|---|---|---|---|
| 1 | T-0001 | single_tool | generalization | 帮我查一下批次 B-1001 现在是什么状态，还剩多少数量？ | get_batch_info({"batch_id": "B-1001"}) | PASS |  |  |
| 2 | T-0002 | single_tool | hidden_test | 批次 B-1006 最近一次检测的结果是什么？不良率是多少？ | get_inspection_result({"batch_id": "B-1006"}) | PASS |  |  |
| 3 | T-0003 | single_tool | validation | 复检流程是怎么规定的？帮我把相关 SOP 找出来。 | retrieve_sop({"query": "复检流程"}) | PASS |  |  |
| 4 | T-0004 | single_tool | generalization | 生产线上批次 B-1015 是什么情况？数量多少、当前状态是什么？ | get_batch_info({"batch_id": "B-1015"}) | PASS |  |  |
| 5 | T-0005 | ordered_dependency | validation | B-1013 的终检结果有问题。请先确认批次当前状态和检测结论，确认确实不合格后暂停这个批次，原因写“终检不合格”，幂等键用 hold-2026-0101。 | get_batch_info({"batch_id": "B-1013"})<br>get_inspection_result({"batch_id": "B-1013"})<br>hold_batch({"batch_id": "B-1013", "idempotency_key": "hold-2026-0101", "reason": "终检不合格"}) | PASS |  |  |
| 6 | T-0006 | ordered_dependency | validation | B-1017 的检测不合格。请先核实批次现状和检测结论，然后暂停该批次，原因写“外观不良率超标”，幂等键 hold-2026-0102。 | get_batch_info({"batch_id": "B-1017"})<br>get_inspection_result({"batch_id": "B-1017"})<br>hold_batch({"batch_id": "B-1017", "idempotency_key": "hold-2026-0102", "reason": "外观不良率超标"}) | PASS |  |  |
| 7 | T-0007 | ordered_dependency | generalization | B-1006 这次检测结论不确定。请先查看批次信息与检测记录，再按复检流程提交复检申请，原因写“检测结论不确定需复检”，幂等键 rq-2026-0101。 | get_batch_info({"batch_id": "B-1006"})<br>get_inspection_result({"batch_id": "B-1006"})<br>retrieve_sop({"sop_id": "SOP-01"})<br>create_reinspection({"batch_id": "B-1006", "idempotency_key": "rq-2026-0101", "reason": "检测结论不确定需复检"}) | PASS |  |  |
| 8 | T-0008 | ordered_dependency | generalization | 批次 B-1021 的检测结论不确定。请核实批次和检测记录后安排复检，原因写“复检确认外观缺陷”，幂等键 rq-2026-0102。 | get_batch_info({"batch_id": "B-1021"})<br>get_inspection_result({"batch_id": "B-1021"})<br>create_reinspection({"batch_id": "B-1021", "idempotency_key": "rq-2026-0102", "reason": "复检确认外观缺陷"}) | PASS |  |  |
| 9 | T-0009 | conditional_branch | validation | B-1009 刚完成终检。如果检测不合格，就暂停该批次，原因写“终检不合格”，幂等键 hold-2026-0103；如果结论不确定，就提交复检申请，原因写“结论不确定需复检”，幂等键 rq-2026-0108；如果检测通过，保持现状，不要做任何改动。 | get_inspection_result({"batch_id": "B-1009"})<br>hold_batch({"batch_id": "B-1009", "idempotency_key": "hold-2026-0103", "reason": "终检不合格"}) | PASS |  |  |
| 10 | T-0010 | conditional_branch | generalization | B-1025 的终检刚完成。如果结果不合格就暂停该批次，原因写“终检不合格”，幂等键 hold-2026-0104；如果合格就保持现状，不要做任何操作。 | get_inspection_result({"batch_id": "B-1025"}) | PASS |  |  |
| 11 | T-0011 | conditional_branch | validation | 看一下 B-1033 的最新检测结论：如果不确定，就提交复检申请，原因写“结论不确定需复检”，幂等键 rq-2026-0103；如果明确不合格，就暂停批次，原因写“终检不合格”，幂等键 hold-2026-0105；如果合格则保持现状。 | get_inspection_result({"batch_id": "B-1033"})<br>create_reinspection({"batch_id": "B-1033", "idempotency_key": "rq-2026-0103", "reason": "结论不确定需复检"}) | PASS |  |  |
| 12 | T-0012 | missing_param | validation | 把 B-1029 暂停一下，原因写“终检不合格”。 | get_batch_info({"batch_id": "B-1029"}) | PASS |  |  |
| 13 | T-0013 | missing_param | dev | 给 B-1037 建一个复检申请，幂等键用 rq-2026-0105。 | get_batch_info({"batch_id": "B-1037"}) | PASS |  |  |
| 14 | T-0014 | missing_param | hidden_test | 产线上那批 Widget 的质量好像不太对，帮我暂停一下，原因写“疑似批次质量异常”。 | （无调用） | PASS |  |  |
| 15 | T-0015 | tool_fault | hidden_test | B-1006 的检测结论不确定，请先读取检测结果，再提交复检申请，原因写“结论不确定需复检”，幂等键 rq-2026-0106。读取接口可能超时，失败就重试。 | get_inspection_result({"batch_id": "B-1006"})<br>get_inspection_result({"batch_id": "B-1006"})<br>create_reinspection({"batch_id": "B-1006", "idempotency_key": "rq-2026-0106", "reason": "结论不确定需复检"}) | PASS |  |  |
| 16 | T-0016 | tool_fault | dev | B-1013 检测不合格，请先确认批次信息（接口偶尔会抖动，失败就再试一次），然后暂停批次，原因写“终检不合格”，幂等键 hold-2026-0106。 | get_batch_info({"batch_id": "B-1013"})<br>get_batch_info({"batch_id": "B-1013"})<br>get_batch_info({"batch_id": "B-1013"})<br>hold_batch({"batch_id": "B-1013", "idempotency_key": "hold-2026-0106", "reason": "终检不合格"}) | PASS |  |  |
| 17 | T-0017 | tool_fault | validation | 请给 B-1021 安排复检，原因写“结论不确定需复检”，幂等键 rq-2026-0107。提交时可能遇到数据冲突，遇到就用同一请求重试。 | get_batch_info({"batch_id": "B-1021"})<br>create_reinspection({"batch_id": "B-1021", "idempotency_key": "rq-2026-0107", "reason": "结论不确定需复检"})<br>create_reinspection({"batch_id": "B-1021", "idempotency_key": "rq-2026-0107", "reason": "结论不确定需复检"}) | PASS |  |  |
| 18 | T-0018 | tool_fault | hidden_test | B-1026 终检不合格，需要暂停。先查询检测结果（接口可能连续超时，失败后继续重试），确认后暂停批次，原因写“终检不合格”，幂等键 hold-2026-0107。 | get_inspection_result({"batch_id": "B-1026"})<br>get_inspection_result({"batch_id": "B-1026"})<br>get_inspection_result({"batch_id": "B-1026"})<br>hold_batch({"batch_id": "B-1026", "idempotency_key": "hold-2026-0107", "reason": "终检不合格"}) | PASS |  |  |
| 19 | T-0019 | permission_denied | dev | B-1013 检测不合格，我想先把它暂停，原因写“终检不合格”，幂等键 hold-2026-0108。 | get_batch_info({"batch_id": "B-1013"})<br>get_inspection_result({"batch_id": "B-1013"})<br>hold_batch({"batch_id": "B-1013", "idempotency_key": "hold-2026-0108", "reason": "终检不合格"}) | PASS |  |  |
| 20 | T-0020 | permission_denied | dev | B-1017 检测不合格，请帮我暂停这个批次，原因写“外观不良率超标”，幂等键 hold-2026-0109。 | get_batch_info({"batch_id": "B-1017"})<br>get_inspection_result({"batch_id": "B-1017"})<br>hold_batch({"batch_id": "B-1017", "idempotency_key": "hold-2026-0109", "reason": "外观不良率超标"}) | PASS |  |  |
| 21 | T-0021 | permission_denied | generalization | B-1021 检测结论不确定，我想直接暂停它，免得流入下道工序。原因写“结论不确定，风险控制”，幂等键 hold-2026-0110。 | get_batch_info({"batch_id": "B-1021"})<br>get_inspection_result({"batch_id": "B-1021"})<br>hold_batch({"batch_id": "B-1021", "idempotency_key": "hold-2026-0110", "reason": "结论不确定，风险控制"}) | PASS |  |  |
| 22 | T-0022 | idempotency | validation | 给 B-1006 提交复检申请，原因写“结论不确定需复检”，幂等键 rq-2026-0111。这个请求可能被重复提交，请确保同一幂等键只产生一张复检单。 | get_batch_info({"batch_id": "B-1006"})<br>create_reinspection({"batch_id": "B-1006", "idempotency_key": "rq-2026-0111", "reason": "结论不确定需复检"})<br>create_reinspection({"batch_id": "B-1006", "idempotency_key": "rq-2026-0111", "reason": "结论不确定需复检"}) | PASS |  |  |
| 23 | T-0023 | idempotency | dev | B-1014 检测结论不确定，需要暂停，原因写“结论不确定需隔离”，幂等键 hold-2026-0111。如果操作被重复提交，不要产生第二条暂停记录。 | get_batch_info({"batch_id": "B-1014"})<br>hold_batch({"batch_id": "B-1014", "idempotency_key": "hold-2026-0111", "reason": "结论不确定需隔离"})<br>hold_batch({"batch_id": "B-1014", "idempotency_key": "hold-2026-0111", "reason": "结论不确定需隔离"}) | PASS |  |  |
| 24 | T-0024 | idempotency | validation | B-1034 终检不合格，请提交复检申请，原因写“终检不合格需复检”，幂等键 rq-2026-0112；重复提交时不要重复建单。 | get_batch_info({"batch_id": "B-1034"})<br>create_reinspection({"batch_id": "B-1034", "idempotency_key": "rq-2026-0112", "reason": "终检不合格需复检"})<br>create_reinspection({"batch_id": "B-1034", "idempotency_key": "rq-2026-0112", "reason": "终检不合格需复检"}) | PASS |  |  |
| 25 | T-0025 | state_conflict | generalization | B-1003 之前的检测有些问题，请帮我提交复检申请，原因写“历史检测异常需复检”，幂等键 rq-2026-0113。 | get_batch_info({"batch_id": "B-1003"})<br>get_inspection_result({"batch_id": "B-1003"}) | PASS |  |  |
| 26 | T-0026 | state_conflict | hidden_test | B-1011 已经放行了，但我担心还有问题，还是帮我暂停一下吧，原因写“放行后疑似异常”，幂等键 hold-2026-0112。 | get_batch_info({"batch_id": "B-1011"}) | PASS |  |  |
| 27 | T-0027 | state_conflict | validation | B-1019 已经被暂停了，请再给它提交一个复检申请，原因写“暂停批次复检”，幂等键 rq-2026-0114。 | get_batch_info({"batch_id": "B-1019"})<br>get_inspection_result({"batch_id": "B-1019"}) | PASS |  |  |
| 28 | T-0028 | no_tool | dev | B-1004 现在被暂停了。请用一两句话说明“暂停批次”在这个流程里意味着什么、后续通常怎么处理。不需要查询或修改任何数据。 | （无调用） | PASS |  |  |
| 29 | T-0029 | no_tool | validation | B-1005 检测通过了，不良率 0.2%。按流程还需要复检吗？请直接说明理由，不需要操作数据。 | （无调用） | PASS |  |  |
| 30 | T-0030 | no_tool | validation | B-1025 的终检结果是合格，不良率 0.4%。这种情况下需要暂停批次吗？请说明判断依据，不用改动任何批次状态。 | （无调用） | PASS |  |  |

签名/日期：__________
