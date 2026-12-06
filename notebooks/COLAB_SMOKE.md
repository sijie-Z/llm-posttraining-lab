# Colab M1 冒烟：一步一步

目标：在 Google Colab（云端）跑 167 个单元测试、30 条任务生成、smoke 评测、dataset-check、147 个负控制变异、审核材料生成；把报告保存到 Google Drive；不训练模型，CU≈0。

## 0. 准备

- 文件：`llm-posttraining-lab-v0.2.1.zip`（与同目录的 `.sha256` 一起）。
- 不需要本地 Python/GPU；所有执行都在 Colab 云端。
- 本项目只用 Python 标准库，**不要在 Colab 里 `pip install` 任何东西**。

## 1. 打开 Colab

1. 打开 https://colab.research.google.com/
2. 新建 notebook，或 `File → Upload notebook` 上传 `notebooks/colab_m1_smoke.ipynb`。
3. `运行时 → 更改运行时类型 → T4 GPU`（可选；CPU 也能跑）。
   - 说明：本项目不使用 GPU；选 GPU 只是为了满足“云端 GPU 环境”的要求。没有 GPU 配额时选 CPU 也可。

## 2. 上传 zip

1. 左侧文件图标 → 上传 → 选择 `llm-posttraining-lab-v0.2.1.zip`。
2. 确认文件在 `/content/llm-posttraining-lab-v0.2.1.zip`。
3. 或在代码单元格运行：

```python
from google.colab import files
files.upload()
```

然后运行 notebook 的第 3 个代码单元格；它会校验文件名含 `v0.2.1`。

## 3. 运行

- `Runtime → Run all`，或依次 `Shift+Enter`。
- 预期结果：
  - `unittest`：167 tests OK
  - `generate`：30 tasks，leakage 0
  - `smoke`：通过
  - `dataset-check`：通过
  - `verifier_audit_v2`：30/30 references，147/147 mutants rejected，9/9 metamorphic
  - `make_audit_sheet`：43 cases（table A 30 / table B 13）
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

- `assert zips`：zip 没上传到 `/content`，或文件名不是 `llm-posttraining-lab-v0.2.1.zip`。
- `ModuleNotFoundError`：确认在 `/content/llm-posttraining-lab` 下运行；notebook 的 bash 单元格已 `cd`。
- `nvidia-smi: command not found`：CPU 运行时；本项目不需要 GPU，继续。
- Drive 授权弹窗：按提示允许；只读写你自己的 Drive。
- 不要在 Colab 里安装任何包；本项目只用标准库。
