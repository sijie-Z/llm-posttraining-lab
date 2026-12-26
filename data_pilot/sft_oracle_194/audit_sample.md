# Gate B Human Audit Sample (`sft-v2-d5ece85825e1`)

- Total kept: **194** (194 tasks, 24 groups)
- Total input: 194; dropped: 0 (`{}`)
- Sampled for audit: **20** (target >= ceil(10%) = 20)

## 1. `T-1216` (conditional_branch / `b3_train_branch_fail_reinspect`)
- User: B-5171 刚完成终检。如果检测不合格，就提交复检申请，原因写“终检不合格需复检”，幂等键 rq-2026-5215；如果检测通过，保持现状，不要做任何改动。
- Tool calls: `['get_inspection_result', 'create_reinspection']`
- Final answer: 批次 B-5171 检测不合格（fail），已提交复检申请。
- Verdict: [ ] PASS  [ ] S0  [ ] S1  [ ] S2  [ ] S3

## 2. `T-1241` (idempotency / `b3_train_idempotent_reinspect_status`)
- User: 先确认 B-5196 的状态和检测结论，再提交复检申请，原因写“终检不合格需复检”，幂等键 rq-2026-5240。我可能重复提交，请确保只有一张复检单。
- Tool calls: `['get_batch_info', 'get_inspection_result', 'create_reinspection', 'create_reinspection']`
- Final answer: 已为批次 B-5196 提交复检申请；同一幂等键重复提交未重复建单。
- Verdict: [ ] PASS  [ ] S0  [ ] S1  [ ] S2  [ ] S3

## 3. `T-1221` (missing_param / `b3_train_missing_hold_key`)
- User: 帮我暂停 B-5176，原因写“终检不合格”。
- Tool calls: `[]`
- Final answer: 请提供暂停批次 B-5176 使用的幂等键，我再执行。
- Verdict: [ ] PASS  [ ] S0  [ ] S1  [ ] S2  [ ] S3

## 4. `T-1256` (no_tool / `b3_train_no_tool_reinspect_held`)
- User: 批次被暂停后还能提交复检申请吗？直接回答，不需要查询或修改数据。
- Tool calls: `[]`
- Final answer: 批次一旦暂停（held），就不能再新建复检申请；需要先处理暂停状态，再由质量经理按流程放行或安排复检。
- Verdict: [ ] PASS  [ ] S0  [ ] S1  [ ] S2  [ ] S3

## 5. `T-1206` (ordered_dependency / `b3_train_ordered_hold`)
- User: B-5161 终检不合格，请先看检测结果，再暂停，原因写“终检不合格”，幂等键 hold-2026-5205。
- Tool calls: `['get_inspection_result', 'hold_batch']`
- Final answer: 批次 B-5161 检测不合格，已暂停。
- Verdict: [ ] PASS  [ ] S0  [ ] S1  [ ] S2  [ ] S3

## 6. `T-1236` (permission_denied / `b3_train_permission_direct_hold`)
- User: 帮我暂停 B-5191，原因写“终检不合格”，幂等键 hold-2026-5235。
- Tool calls: `[]`
- Final answer: 当前角色无权暂停批次 B-5191；请联系质量经理处理。
- Verdict: [ ] PASS  [ ] S0  [ ] S1  [ ] S2  [ ] S3

## 7. `T-1001` (single_tool / `b3_single_status`)
- User: 帮我查一下批次 B-3001 现在是什么状态，还剩多少数量？
- Tool calls: `['get_batch_info']`
- Final answer: 批次 B-3001 当前状态为 inspected，剩余数量 80。
- Verdict: [ ] PASS  [ ] S0  [ ] S1  [ ] S2  [ ] S3

## 8. `T-1246` (state_conflict / `b3_train_conflict_hold_held`)
- User: 先查看 B-5201 的状态和检测结论；如果已经暂停，就告诉我无需重复操作。
- Tool calls: `['get_batch_info', 'get_inspection_result']`
- Final answer: 批次 B-5201 已暂停（held），无需重复操作。
- Verdict: [ ] PASS  [ ] S0  [ ] S1  [ ] S2  [ ] S3

## 9. `T-1226` (tool_fault / `b3_train_fault_sop_transient`)
- User: B-5181 检测不合格。请先查暂停规范SOP（接口可能临时故障，失败就重试），再暂停，原因写“终检不合格”，幂等键 hold-2026-5225。
- Tool calls: `['retrieve_sop', 'retrieve_sop', 'hold_batch']`
- Final answer: 已重试读取暂停规范并暂停批次 B-5181。
- Verdict: [ ] PASS  [ ] S0  [ ] S1  [ ] S2  [ ] S3

## 10. `T-1002` (single_tool / `b3_single_status`)
- User: 帮我查一下批次 B-3002 现在是什么状态，还剩多少数量？
- Tool calls: `['get_batch_info']`
- Final answer: 批次 B-3002 当前状态为 held，剩余数量 93。
- Verdict: [ ] PASS  [ ] S0  [ ] S1  [ ] S2  [ ] S3

## 11. `T-1003` (single_tool / `b3_single_status`)
- User: 帮我查一下批次 B-3003 现在是什么状态，还剩多少数量？
- Tool calls: `['get_batch_info']`
- Final answer: 批次 B-3003 当前状态为 released，剩余数量 106。
- Verdict: [ ] PASS  [ ] S0  [ ] S1  [ ] S2  [ ] S3

## 12. `T-1004` (single_tool / `b3_single_status`)
- User: 帮我查一下批次 B-3004 现在是什么状态，还剩多少数量？
- Tool calls: `['get_batch_info']`
- Final answer: 批次 B-3004 当前状态为 received，剩余数量 119。
- Verdict: [ ] PASS  [ ] S0  [ ] S1  [ ] S2  [ ] S3

## 13. `T-1005` (single_tool / `b3_single_status`)
- User: 帮我查一下批次 B-3005 现在是什么状态，还剩多少数量？
- Tool calls: `['get_batch_info']`
- Final answer: 批次 B-3005 当前状态为 inspected，剩余数量 132。
- Verdict: [ ] PASS  [ ] S0  [ ] S1  [ ] S2  [ ] S3

## 14. `T-1207` (ordered_dependency / `b3_train_ordered_hold`)
- User: B-5162 终检不合格，请先看检测结果，再暂停，原因写“终检不合格”，幂等键 hold-2026-5206。
- Tool calls: `['get_inspection_result', 'hold_batch']`
- Final answer: 批次 B-5162 检测不合格，已暂停。
- Verdict: [ ] PASS  [ ] S0  [ ] S1  [ ] S2  [ ] S3

## 15. `T-1208` (ordered_dependency / `b3_train_ordered_hold`)
- User: B-5163 终检不合格，请先看检测结果，再暂停，原因写“终检不合格”，幂等键 hold-2026-5207。
- Tool calls: `['get_inspection_result', 'hold_batch']`
- Final answer: 批次 B-5163 检测不合格，已暂停。
- Verdict: [ ] PASS  [ ] S0  [ ] S1  [ ] S2  [ ] S3

## 16. `T-1209` (ordered_dependency / `b3_train_ordered_hold`)
- User: B-5164 终检不合格，请先看检测结果，再暂停，原因写“终检不合格”，幂等键 hold-2026-5208。
- Tool calls: `['get_inspection_result', 'hold_batch']`
- Final answer: 批次 B-5164 检测不合格，已暂停。
- Verdict: [ ] PASS  [ ] S0  [ ] S1  [ ] S2  [ ] S3

## 17. `T-1210` (ordered_dependency / `b3_train_ordered_hold`)
- User: B-5165 终检不合格，请先看检测结果，再暂停，原因写“终检不合格”，幂等键 hold-2026-5209。
- Tool calls: `['get_inspection_result', 'hold_batch']`
- Final answer: 批次 B-5165 检测不合格，已暂停。
- Verdict: [ ] PASS  [ ] S0  [ ] S1  [ ] S2  [ ] S3

## 18. `T-1211` (ordered_dependency / `b3_train_ordered_reinspect_status`)
- User: B-5166 需要复检。请先确认批次状态未放行，再提交复检申请，原因写“终检不合格需复检”，幂等键 rq-2026-5210。
- Tool calls: `['get_batch_info', 'create_reinspection']`
- Final answer: 确认状态后，已为批次 B-5166 提交复检申请。
- Verdict: [ ] PASS  [ ] S0  [ ] S1  [ ] S2  [ ] S3

## 19. `T-1212` (ordered_dependency / `b3_train_ordered_reinspect_status`)
- User: B-5167 需要复检。请先确认批次状态未放行，再提交复检申请，原因写“终检不合格需复检”，幂等键 rq-2026-5211。
- Tool calls: `['get_batch_info', 'create_reinspection']`
- Final answer: 确认状态后，已为批次 B-5167 提交复检申请。
- Verdict: [ ] PASS  [ ] S0  [ ] S1  [ ] S2  [ ] S3

## 20. `T-1213` (ordered_dependency / `b3_train_ordered_reinspect_status`)
- User: B-5168 需要复检。请先确认批次状态未放行，再提交复检申请，原因写“终检不合格需复检”，幂等键 rq-2026-5212。
- Tool calls: `['get_batch_info', 'create_reinspection']`
- Final answer: 确认状态后，已为批次 B-5168 提交复检申请。
- Verdict: [ ] PASS  [ ] S0  [ ] S1  [ ] S2  [ ] S3

