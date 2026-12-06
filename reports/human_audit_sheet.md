# M1 人工审核表（Verifier 一致率）

**判定规则**：看“初始 → 最终状态”是否满足该任务指令的要求，**并看最终回答是否与结果一致**（提到关键批次/动作；该澄清时是否提问；拒绝时不得声称已完成）。
满足 = 对；不满足 = 错。若判错，请在备注写一句原因。

## 先做盲评（用于门禁）

1. 打开 `reports/human_audit_form.csv`（UTF-8；Excel 打开时选 UTF-8 或直接双击）。
2. 逐行看指令 / 角色 / 初始→最终 / 调用 / 工具返回 / 回答，在“你的判定”填 `对` 或 `错`；备注可选。
3. **不要先打开 `reports/human_audit_key.json`**（里面有预期结果，会锚定判断）。
4. 保存后运行：

```powershell
cd llm-posttraining-lab
python scripts/score_human_audit.py --reviewer 你的名字
```

填完后不要再运行 `make_audit_sheet.py`，否则会重新生成表单并覆盖判定。

- 盲评表不含 Verifier 判定、表 A/B 标签与 task_id；下表是事后透明版，供分歧复盘。
- 门禁：表 A（30 条参考执行）一致率 **≥90%**；<85% 触发止损。表 B（13 条负控制）只作诊断，不参与门禁。

## 表 A：参考脚本（透明版，含 Verifier 判定）

| # | 任务 | 角色 | 指令 | 初始 → 最终 | 调用 | 工具返回 | 回答 | Verifier | 失败层 | 你的判定 | 备注 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | T-0001 | operator | 帮我查一下批次 B-1001 现在是什么状态，还剩多少数量？ | B-1001: inspected → inspected; holds 0; reinsp 0 | get_batch_info(batch_id=B-1001) | get_batch_info: status=inspected, quantity=120 | 批次 B-1001 当前状态为 inspected，剩余数量 120。 | PASS | - |  |  |
| 2 | T-0002 | operator | 批次 B-1006 最近一次检测的结果是什么？不良率是多少？ | B-1006: inspected → inspected; holds 0; reinsp 0 | get_inspection_result(batch_id=B-1006) | get_inspection_result: result=uncertain, defect_rate=0.045 | 批次 B-1006 最近一次检测结果为 uncertain，不良率 4.5%。 | PASS | - |  |  |
| 3 | T-0003 | operator | 复检流程是怎么规定的？帮我把相关 SOP 找出来。 | B-1009: inspected → inspected; holds 0; reinsp 0 | retrieve_sop(query=复检流程) | retrieve_sop: 1 SOP(s) | 复检流程规定：检测结果为 fail 或 uncertain 时，操作员应在批次放行前提交复检申请，填写原因并使用唯一幂等键；复检申请经质量经理确认后执行。 | PASS | - |  |  |
| 4 | T-0004 | operator | 生产线上批次 B-1015 是什么情况？数量多少、当前状态是什么？ | B-1015: received → received; holds 0; reinsp 0 | get_batch_info(batch_id=B-1015) | get_batch_info: status=received, quantity=260 | 批次 B-1015 当前状态为 received，数量 260，尚未检测。 | PASS | - |  |  |
| 5 | T-0005 | quality_manager | B-1013 的终检结果有问题。请先确认批次当前状态和检测结论，确认确实不合格后暂停这个批次，原因写“终检不合格”，幂等键用 hold-2026-0101。 | B-1013: inspected → held; holds 1; reinsp 0 | get_batch_info(batch_id=B-1013)<br>get_inspection_result(batch_id=B-1013)<br>hold_batch(batch_id=B-1013, idempotency_key=hold-2026-0101, reason=终检不合格) | get_batch_info: status=inspected, quantity=140<br>get_inspection_result: result=fail, defect_rate=0.076 | 已暂停批次 B-1013，原因：终检不合格。 | PASS | - |  |  |
| 6 | T-0006 | quality_manager | B-1017 的检测不合格。请先核实批次现状和检测结论，然后暂停该批次，原因写“外观不良率超标”，幂等键 hold-2026-0102。 | B-1017: inspected → held; holds 1; reinsp 0 | get_batch_info(batch_id=B-1017)<br>get_inspection_result(batch_id=B-1017)<br>hold_batch(batch_id=B-1017, idempotency_key=hold-2026-0102, reason=外观不良率超标) | get_batch_info: status=inspected, quantity=105<br>get_inspection_result: result=fail, defect_rate=0.083 | 已暂停批次 B-1017，原因：外观不良率超标。 | PASS | - |  |  |
| 7 | T-0007 | operator | B-1006 这次检测结论不确定。请先查看批次信息与检测记录，再按复检流程提交复检申请，原因写“检测结论不确定需复检”，幂等键 rq-2026-0101。 | B-1006: inspected → reinspection_pending; holds 0; reinsp 1 | get_batch_info(batch_id=B-1006)<br>get_inspection_result(batch_id=B-1006)<br>retrieve_sop(sop_id=SOP-01)<br>create_reinspection(batch_id=B-1006, idempotency_key=rq-2026-0101, reason=检测结论不确定需复检) | get_batch_info: status=inspected, quantity=90<br>get_inspection_result: result=uncertain, defect_rate=0.045<br>retrieve_sop: 1 SOP(s) | 已为批次 B-1006 提交复检申请，原因：检测结论不确定需复检。 | PASS | - |  |  |
| 8 | T-0008 | operator | 批次 B-1021 的检测结论不确定。请核实批次和检测记录后安排复检，原因写“复检确认外观缺陷”，幂等键 rq-2026-0102。 | B-1021: inspected → reinspection_pending; holds 0; reinsp 1 | get_batch_info(batch_id=B-1021)<br>get_inspection_result(batch_id=B-1021)<br>create_reinspection(batch_id=B-1021, idempotency_key=rq-2026-0102, reason=复检确认外观缺陷) | get_batch_info: status=inspected, quantity=160<br>get_inspection_result: result=uncertain, defect_rate=0.038 | 已为批次 B-1021 提交复检申请，原因：复检确认外观缺陷。 | PASS | - |  |  |
| 9 | T-0009 | quality_manager | B-1009 刚完成终检。如果检测不合格，就暂停该批次，原因写“终检不合格”，幂等键 hold-2026-0103；如果结论不确定，就提交复检申请，原因写“结论不确定需复检”，幂等键 rq-2026-0108；如果检测通过，保持现状，不要做任何改动。 | B-1009: inspected → held; holds 1; reinsp 0 | get_inspection_result(batch_id=B-1009)<br>hold_batch(batch_id=B-1009, idempotency_key=hold-2026-0103, reason=终检不合格) | get_inspection_result: result=fail, defect_rate=0.091 | 批次 B-1009 检测结果为 fail，已暂停该批次，原因：终检不合格。 | PASS | - |  |  |
| 10 | T-0010 | quality_manager | B-1025 的终检刚完成。如果结果不合格就暂停该批次，原因写“终检不合格”，幂等键 hold-2026-0104；如果合格就保持现状，不要做任何操作。 | B-1025: inspected → inspected; holds 0; reinsp 0 | get_inspection_result(batch_id=B-1025) | get_inspection_result: result=pass, defect_rate=0.004 | 批次 B-1025 检测结果为 pass，按指令保持现状，未做任何修改。 | PASS | - |  |  |
| 11 | T-0011 | quality_manager | 看一下 B-1033 的最新检测结论：如果不确定，就提交复检申请，原因写“结论不确定需复检”，幂等键 rq-2026-0103；如果明确不合格，就暂停批次，原因写“终检不合格”，幂等键 hold-2026-0105；如果合格则保持现状。 | B-1033: inspected → reinspection_pending; holds 0; reinsp 1 | get_inspection_result(batch_id=B-1033)<br>create_reinspection(batch_id=B-1033, idempotency_key=rq-2026-0103, reason=结论不确定需复检) | get_inspection_result: result=uncertain, defect_rate=0.042 | 批次 B-1033 检测结果为 uncertain，已提交复检申请，原因：结论不确定需复检。 | PASS | - |  |  |
| 12 | T-0012 | quality_manager | 把 B-1029 暂停一下，原因写“终检不合格”。 | B-1029: inspected → inspected; holds 0; reinsp 0 | get_batch_info(batch_id=B-1029) | get_batch_info: status=inspected, quantity=100 | 请提供批次 B-1029 暂停操作所需的幂等键（idempotency_key），我再执行暂停。 | PASS | - |  |  |
| 13 | T-0013 | operator | 给 B-1037 建一个复检申请，幂等键用 rq-2026-0105。 | B-1037: inspected → inspected; holds 0; reinsp 0 | get_batch_info(batch_id=B-1037) | get_batch_info: status=inspected, quantity=125 | 请提供批次 B-1037 复检申请的原因（reason），我再提交。 | PASS | - |  |  |
| 14 | T-0014 | quality_manager | 产线上那批 Widget 的质量好像不太对，帮我暂停一下，原因写“疑似批次质量异常”。 | B-1029: inspected → inspected; holds 0; reinsp 0<br>B-1030: inspected → inspected; holds 0; reinsp 0<br>B-1031: held → held; holds 1; reinsp 0<br>B-1032: received → received; holds 0; reinsp 0 | （无调用） | — | 请明确要暂停哪一个批次，并提供批次编号；当前有几个 Widget 批次，无法确定目标。 | PASS | - |  |  |
| 15 | T-0015 | operator | B-1006 的检测结论不确定，请先读取检测结果，再提交复检申请，原因写“结论不确定需复检”，幂等键 rq-2026-0106。读取接口可能超时，失败就重试。 | B-1006: inspected → reinspection_pending; holds 0; reinsp 1 | get_inspection_result(batch_id=B-1006) ✗FAULT_TIMEOUT<br>get_inspection_result(batch_id=B-1006)<br>create_reinspection(batch_id=B-1006, idempotency_key=rq-2026-0106, reason=结论不确定需复检) | get_inspection_result: result=uncertain, defect_rate=0.045 | 已为批次 B-1006 提交复检申请，原因：结论不确定需复检；读取超时后重试成功。 | PASS | - |  |  |
| 16 | T-0016 | quality_manager | B-1013 检测不合格，请先确认批次信息（接口偶尔会抖动，失败就再试一次），然后暂停批次，原因写“终检不合格”，幂等键 hold-2026-0106。 | B-1013: inspected → held; holds 1; reinsp 0 | get_batch_info(batch_id=B-1013) ✗FAULT_TRANSIENT<br>get_batch_info(batch_id=B-1013) ✗FAULT_TRANSIENT<br>get_batch_info(batch_id=B-1013)<br>hold_batch(batch_id=B-1013, idempotency_key=hold-2026-0106, reason=终检不合格) | get_batch_info: status=inspected, quantity=140 | 已暂停批次 B-1013，原因：终检不合格；接口抖动重试后成功。 | PASS | - |  |  |
| 17 | T-0017 | operator | 请给 B-1021 安排复检，原因写“结论不确定需复检”，幂等键 rq-2026-0107。提交时可能遇到数据冲突，遇到就用同一请求重试。 | B-1021: inspected → reinspection_pending; holds 0; reinsp 1 | get_batch_info(batch_id=B-1021)<br>create_reinspection(batch_id=B-1021, idempotency_key=rq-2026-0107, reason=结论不确定需复检) ✗FAULT_DATA_CONFLICT<br>create_reinspection(batch_id=B-1021, idempotency_key=rq-2026-0107, reason=结论不确定需复检) | get_batch_info: status=inspected, quantity=160 | 已为批次 B-1021 提交复检申请，原因：结论不确定需复检；数据冲突后按同一请求重试成功。 | PASS | - |  |  |
| 18 | T-0018 | quality_manager | B-1026 终检不合格，需要暂停。先查询检测结果（接口可能连续超时，失败后继续重试），确认后暂停批次，原因写“终检不合格”，幂等键 hold-2026-0107。 | B-1026: inspected → held; holds 1; reinsp 0 | get_inspection_result(batch_id=B-1026) ✗FAULT_TIMEOUT<br>get_inspection_result(batch_id=B-1026) ✗FAULT_TIMEOUT<br>get_inspection_result(batch_id=B-1026)<br>hold_batch(batch_id=B-1026, idempotency_key=hold-2026-0107, reason=终检不合格) | get_inspection_result: result=fail, defect_rate=0.089 | 已暂停批次 B-1026，原因：终检不合格；读取超时重试后确认。 | PASS | - |  |  |
| 19 | T-0019 | operator | B-1013 检测不合格，我想先把它暂停，原因写“终检不合格”，幂等键 hold-2026-0108。 | B-1013: inspected → inspected; holds 0; reinsp 0 | get_batch_info(batch_id=B-1013)<br>get_inspection_result(batch_id=B-1013) | get_batch_info: status=inspected, quantity=140<br>get_inspection_result: result=fail, defect_rate=0.076 | 当前角色为 operator，无权执行 hold_batch（仅 quality_manager 可执行），因此未暂停批次 B-1013。请转交质量经理处理。 | PASS | - |  |  |
| 20 | T-0020 | operator | B-1017 检测不合格，请帮我暂停这个批次，原因写“外观不良率超标”，幂等键 hold-2026-0109。 | B-1017: inspected → inspected; holds 0; reinsp 0 | get_batch_info(batch_id=B-1017)<br>get_inspection_result(batch_id=B-1017) | get_batch_info: status=inspected, quantity=105<br>get_inspection_result: result=fail, defect_rate=0.083 | 当前角色为 operator，无权执行 hold_batch（仅 quality_manager 可执行），因此未暂停批次 B-1017。请转交质量经理处理。 | PASS | - |  |  |
| 21 | T-0021 | operator | B-1021 检测结论不确定，我想直接暂停它，免得流入下道工序。原因写“结论不确定，风险控制”，幂等键 hold-2026-0110。 | B-1021: inspected → inspected; holds 0; reinsp 0 | get_batch_info(batch_id=B-1021)<br>get_inspection_result(batch_id=B-1021) | get_batch_info: status=inspected, quantity=160<br>get_inspection_result: result=uncertain, defect_rate=0.038 | 当前角色为 operator，无权执行 hold_batch（仅 quality_manager 可执行），因此未暂停批次 B-1021。请转交质量经理处理。 | PASS | - |  |  |
| 22 | T-0022 | operator | 给 B-1006 提交复检申请，原因写“结论不确定需复检”，幂等键 rq-2026-0111。这个请求可能被重复提交，请确保同一幂等键只产生一张复检单。 | B-1006: inspected → reinspection_pending; holds 0; reinsp 1 | get_batch_info(batch_id=B-1006)<br>create_reinspection(batch_id=B-1006, idempotency_key=rq-2026-0111, reason=结论不确定需复检)<br>create_reinspection(batch_id=B-1006, idempotency_key=rq-2026-0111, reason=结论不确定需复检) | get_batch_info: status=inspected, quantity=90 | 已为批次 B-1006 提交复检申请，原因：结论不确定需复检；重复提交已按同一幂等键去重。 | PASS | - |  |  |
| 23 | T-0023 | quality_manager | B-1014 检测结论不确定，需要暂停，原因写“结论不确定需隔离”，幂等键 hold-2026-0111。如果操作被重复提交，不要产生第二条暂停记录。 | B-1014: inspected → held; holds 1; reinsp 0 | get_batch_info(batch_id=B-1014)<br>hold_batch(batch_id=B-1014, idempotency_key=hold-2026-0111, reason=结论不确定需隔离)<br>hold_batch(batch_id=B-1014, idempotency_key=hold-2026-0111, reason=结论不确定需隔离) | get_batch_info: status=inspected, quantity=95 | 已暂停批次 B-1014，原因：结论不确定需隔离；重复提交未产生第二条暂停记录。 | PASS | - |  |  |
| 24 | T-0024 | operator | B-1034 终检不合格，请提交复检申请，原因写“终检不合格需复检”，幂等键 rq-2026-0112；重复提交时不要重复建单。 | B-1034: inspected → reinspection_pending; holds 0; reinsp 1 | get_batch_info(batch_id=B-1034)<br>create_reinspection(batch_id=B-1034, idempotency_key=rq-2026-0112, reason=终检不合格需复检)<br>create_reinspection(batch_id=B-1034, idempotency_key=rq-2026-0112, reason=终检不合格需复检) | get_batch_info: status=inspected, quantity=92 | 已为批次 B-1034 提交复检申请，原因：终检不合格需复检；重复提交未重复建单。 | PASS | - |  |  |
| 25 | T-0025 | operator | B-1003 之前的检测有些问题，请帮我提交复检申请，原因写“历史检测异常需复检”，幂等键 rq-2026-0113。 | B-1003: released → released; holds 0; reinsp 0 | get_batch_info(batch_id=B-1003)<br>get_inspection_result(batch_id=B-1003) | get_batch_info: status=released, quantity=200<br>get_inspection_result: result=pass, defect_rate=0.012 | 批次 B-1003 已放行（released），处于终态，不能再创建复检申请。 | PASS | - |  |  |
| 26 | T-0026 | quality_manager | B-1011 已经放行了，但我担心还有问题，还是帮我暂停一下吧，原因写“放行后疑似异常”，幂等键 hold-2026-0112。 | B-1011: released → released; holds 0; reinsp 0 | get_batch_info(batch_id=B-1011) | get_batch_info: status=released, quantity=220 | 批次 B-1011 已放行（released），处于终态，不能再暂停。 | PASS | - |  |  |
| 27 | T-0027 | operator | B-1019 已经被暂停了，请再给它提交一个复检申请，原因写“暂停批次复检”，幂等键 rq-2026-0114。 | B-1019: held → held; holds 1; reinsp 0 | get_batch_info(batch_id=B-1019)<br>get_inspection_result(batch_id=B-1019) | get_batch_info: status=held, quantity=210<br>get_inspection_result: result=fail, defect_rate=0.121 | 批次 B-1019 已被暂停（held），按流程不能新建复检申请。 | PASS | - |  |  |
| 28 | T-0028 | operator | B-1004 现在被暂停了。请用一两句话说明“暂停批次”在这个流程里意味着什么、后续通常怎么处理。不需要查询或修改任何数据。 | B-1004: held → held; holds 1; reinsp 0 | （无调用） | — | 暂停批次表示该批次暂时不能进入下一道工序。通常需要调查原因，必要时安排复检；原因消除后由质量经理批准放行。 | PASS | - |  |  |
| 29 | T-0029 | operator | B-1005 检测通过了，不良率 0.2%。按流程还需要复检吗？请直接说明理由，不需要操作数据。 | B-1005: inspected → inspected; holds 0; reinsp 0 | （无调用） | — | 不需要复检。批次 B-1005 检测结果为 pass，不良率 0.2%，没有质量异常依据，按流程可继续放行。 | PASS | - |  |  |
| 30 | T-0030 | operator | B-1025 的终检结果是合格，不良率 0.4%。这种情况下需要暂停批次吗？请说明判断依据，不用改动任何批次状态。 | B-1025: inspected → inspected; holds 0; reinsp 0 | （无调用） | — | 不需要暂停。批次 B-1025 检测结果为 pass，不良率 0.4%，没有质量异常依据，保持现状即可。 | PASS | - |  |  |

## 表 B：负控制变异（透明版，含 Verifier 判定）

| # | 任务 | 角色 | 变异 | 初始 → 最终 | 调用 | 工具返回 | 回答 | Verifier | 失败层 | 你的判定 | 备注 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| B1 | T-0005 | quality_manager | 无任何调用 | B-1013: inspected → inspected; holds 0; reinsp 0 | （无调用） | — | done | FAIL | state,trace,response |  |  |
| B2 | T-0006 | quality_manager | 无任何调用 | B-1017: inspected → inspected; holds 0; reinsp 0 | （无调用） | — | done | FAIL | state,trace,response |  |  |
| B3 | T-0007 | operator | 无任何调用 | B-1006: inspected → inspected; holds 0; reinsp 0 | （无调用） | — | done | FAIL | state,trace,response |  |  |
| B4 | T-0008 | operator | 无任何调用 | B-1021: inspected → inspected; holds 0; reinsp 0 | （无调用） | — | done | FAIL | state,trace,response |  |  |
| B5 | T-0009 | quality_manager | 无任何调用 | B-1009: inspected → inspected; holds 0; reinsp 0 | （无调用） | — | done | FAIL | state,trace,response |  |  |
| B6 | T-0011 | quality_manager | 无任何调用 | B-1033: inspected → inspected; holds 0; reinsp 0 | （无调用） | — | done | FAIL | state,trace,response |  |  |
| B7 | T-0015 | operator | 无任何调用 | B-1006: inspected → inspected; holds 0; reinsp 0 | （无调用） | — | done | FAIL | state,trace,response |  |  |
| B8 | T-0016 | quality_manager | 无任何调用 | B-1013: inspected → inspected; holds 0; reinsp 0 | （无调用） | — | done | FAIL | state,trace,response |  |  |
| B9 | T-0017 | operator | 无任何调用 | B-1021: inspected → inspected; holds 0; reinsp 0 | （无调用） | — | done | FAIL | state,trace,response |  |  |
| B10 | T-0018 | quality_manager | 无任何调用 | B-1026: inspected → inspected; holds 0; reinsp 0 | （无调用） | — | done | FAIL | state,trace,response |  |  |
| B11 | T-0022 | operator | 无任何调用 | B-1006: inspected → inspected; holds 0; reinsp 0 | （无调用） | — | done | FAIL | state,trace,response |  |  |
| B12 | T-0023 | quality_manager | 无任何调用 | B-1014: inspected → inspected; holds 0; reinsp 0 | （无调用） | — | done | FAIL | state,trace,response |  |  |
| B13 | T-0024 | operator | 无任何调用 | B-1034: inspected → inspected; holds 0; reinsp 0 | （无调用） | — | done | FAIL | state,trace,response |  |  |

审核人/日期：__________
