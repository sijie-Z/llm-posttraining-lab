# Colab M1 冒烟：一步一步

目标：在 Google Colab（云端）跑 193 个单元测试、52 条公开任务生成、smoke 评测、dataset-check、361 个负控制变异、60-case 审核材料生成；把报告保存到 Google Drive；不训练模型，CU≈0。

## 0. 一分钟版

1. 直接点这个链接打开 notebook：
   https://colab.research.google.com/github/sijie-Z/llm-posttraining-lab/blob/main/notebooks/colab_m1_smoke.ipynb
2. `Runtime → Run all`。
3. 看到 `reports saved to: /content/drive/MyDrive/AI_Forge/runs/<timestamp>/` 后，`Runtime → Disconnect and delete runtime`。

**不需要手动上传 zip。** notebook 会自动从 GitHub tag `v0.3.2` 下载代码。

## 1. 打开 Colab

- 推荐：直接点上面的链接；这是 GitHub 上的 notebook，Colab 会直接打开。
- 如果链接打不开：打开 https://colab.research.google.com/ → `文件 → 上传笔记本` → 选择 `notebooks/colab_m1_smoke.ipynb`。
- `运行时 → 更改运行时类型 → T4 GPU`（可选；CPU 也能跑）。
  - 说明：本项目不使用 GPU；选 GPU 只是为了满足“云端 GPU 环境”的要求。没有 GPU 配额时选 CPU 也可。

## 2. 代码从哪里来

- notebook 的第 2 个代码单元格（显示 `downloading:` 的那个）会自动下载：
  `https://github.com/sijie-Z/llm-posttraining-lab/archive/refs/tags/v0.3.2.zip`
  然后解压到 `/content/llm-posttraining-lab`。
- 如果 GitHub 下载失败，手动把 `llm-posttraining-lab-v0.3.2.zip` 上传到 `/content`（左侧文件夹图标 → 上传），再重跑该单元格；它会优先用你上传的 zip。
- 本项目只用 Python 标准库，**不要在 Colab 里 `pip install` 任何东西**。

## 3. 运行

- `Runtime → Run all`，或依次 `Shift+Enter`。
- 预期结果：
  - `unittest`：193 tests OK
  - `generate`：52 public tasks，leakage 0（train 12 / dev 8 / validation 16 / generalization 16）
  - `smoke`：8/8 PASS
  - `dataset-check`：0 violations
  - `verifier_audit_v2`：52/52 references，361/361 mutants rejected，14/14 metamorphic
  - `make_audit_sheet`：60 cases（table A 35 / table B 25；case_id 为不透明 `C-…`）
- 任何一步失败：bash 单元格会立即停止；把 `reports/colab_console.log` 最后 50 行发我。

## 4. 保存结果（关键）

- 倒数第二个代码单元格会挂载 Google Drive，并复制到：
  `/content/drive/MyDrive/AI_Forge/runs/<YYYYMMDD-HHMMSS>/`
- 里面应包含：
  - `colab_console.log`（完整控制台输出）
  - `colab_run_summary.json`（环境、Python、GPU、状态）
  - `smoke_report.json` / `.md`
  - `verifier_audit_v2.json` / `.md`
  - `human_audit_*` 等报告
- **确认打印 `reports saved to: ...` 后**再断开。
- 如果 Drive 挂载失败：先运行

```python
from google.colab import drive
drive.mount("/content/drive")
```

按弹窗授权，再重跑保存单元格；或把 `/content/llm-posttraining-lab/reports` 打包下载。

## 5. 断开（避免空烧 CU）

- `运行时 → 断开连接`；推荐 `运行时 → 断开连接并删除运行时`。
- 或在代码单元格运行：

```python
from google.colab import runtime
runtime.unassign()
```

- Colab 虚拟机会被回收；未保存到 Drive 的东西会丢失。

## 6. 把结果给我

- 把 Drive 里的 `runs/<timestamp>/` 分享链接发我，或下载 `colab_console.log` + `colab_run_summary.json` 上传。
- 我会把这次 Colab 运行的摘要写进 `reports/` 并提交到 GitHub；如果全部通过，M1 的“云端可复现”这一项就闭环。

## 常见问题

- `HTTP Error 404`：tag `v0.3.2` 还没发布，或 GitHub 暂时不可达；手动上传 `llm-posttraining-lab-v0.3.2.zip` 到 `/content` 后重跑第 2 个代码单元格。
- `ModuleNotFoundError`：确认在 `/content/llm-posttraining-lab` 下运行；notebook 的 bash 单元格已 `cd`。
- `nvidia-smi: command not found`：CPU 运行时；本项目不需要 GPU，继续。
- Drive 授权弹窗：按提示允许；只读写你自己的 Drive。
- 不要在 Colab 里安装任何包；本项目只用标准库。
