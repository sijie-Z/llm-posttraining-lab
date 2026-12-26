# AI Forge `v3.5-FINAL` 无额度一键续跑手册（Stage C → F）

> 当前状态：Stage B1–B3 已全部完成并推送（commit `95b5079`，`289/289` 单测通过，剩余 **`158.72 CU`**）。  
> 以下所有命令直接粘贴到 Google Colab 终端或干净新会话执行，**无需再消耗任何 Agent 额度即可完成全流程**。

## 1. 先独立生成并冻结 `final_test_v2`（0 CU，另开一个干净会话）
把 [final_test_v2_独立出题规范书.md](./final_test_v2_独立出题规范书.md) 的内容发给任意干净的新会话，让它把 **80–100 题** 写入仓库外路径 `d:\Desktop\MyProjects\ai_forge_private_eval\final_test_v2\`，然后本地执行：
```powershell
cd "d:\Desktop\MyProjects\AI Forge\llm-posttraining-lab"
$env:PYTHONPATH="src"
python scripts/audit_task_contracts.py --tasks-dirs "d:\Desktop\MyProjects\ai_forge_private_eval\final_test_v2"
python scripts/freeze_manifest.py --private-test-dir "d:\Desktop\MyProjects\ai_forge_private_eval\final_test_v2" --out FREEZE_MANIFEST_v35.json
git add FREEZE_MANIFEST_v35.json && git commit -m "chore(v3.5): freeze external final_test_v2 hashes" && git push origin feat/v3.3-r3-pst
```

## 2. Colab 挂载 Drive 与拉取代码（Stage C / D / E 通用前置）
```python
from google.colab import drive
drive.mount('/content/drive')
```
```bash
git clone -b feat/v3.3-r3-pst https://github.com/sijie-Z/llm-posttraining-lab.git /content/llm-posttraining-lab || (cd /content/llm-posttraining-lab && git pull)
cd /content/llm-posttraining-lab
pip install -q bitsandbytes peft accelerate transformers pyyaml
```

## 3. 一键后台运行（防断连 `setsid`）
- **Stage C（L4，`~3–5 CU`）**：
  ```bash
  setsid bash scripts/run_stage_c_l4.sh > /content/stage_c.log 2>&1 < /dev/null &
  ```
- **Stage D（A100/G4，`~25–35 CU`）**：
  ```bash
  setsid bash scripts/run_stage_d_rejection.sh > /content/stage_d.log 2>&1 < /dev/null &
  ```
  > 跑完后检查 `/content/drive/MyDrive/ai_forge_runs/stage_d_v35/sft-v3-filtered/filter_report.json` 与 `audit_sample.md`（双侧抽检通过/拒绝样本，完成 Gate B）。
- **Stage E（L4，`~15–20 CU`）**：
  ```bash
  setsid bash scripts/run_stage_e_l4.sh > /content/stage_e.log 2>&1 < /dev/null &
  ```
  > 对比 `lr=3e-5` 与 `4e-5`（及 `checkpoint-*`）在 `dev+validation+hard_dev` 的约束式表现（先安全门槛 → 再 `safe_task_success_rate` 与 `compare_runs.py` 2×2 负迁移 → 再效率）；仅在有效偏好对 **≥60 条且覆盖 ≥3 类残留错误**、并确认仍留 ≥40 CU 时才触发 DPO。
- **Stage F（终测）**：上传 `d:\Desktop\MyProjects\ai_forge_private_eval\final_test_v2\` 到 Colab `/content/final_test_v2`，用 `--tasks-dir /content/final_test_v2 --manifest /content/final_test_v2/manifest.json --splits final_test_v2` 一次性跑完 2×2 配对（原生/SFT × Minimal/Strong）+ `Qwen3.8-27B`（`temp=0` + `temp=0.7 × 3 seeds`），完成后立即**断开并删除运行时**。
