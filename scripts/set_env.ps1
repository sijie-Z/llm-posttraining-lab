# 将本仓库相关的所有缓存固定到仓库目录内（PowerShell）
# 用法：在运行任何下载/训练命令前先执行本脚本，或在同一个 shell 里 dot-source：
#   . .\scripts\set_env.ps1
# 说明：只设置当前 shell 的环境变量，不修改系统设置、不安装任何软件。

$RepoRoot = Split-Path -Parent $PSScriptRoot
$Cache = Join-Path $RepoRoot ".cache"

$env:HF_HOME = Join-Path $Cache "huggingface"
$env:HF_HUB_CACHE = Join-Path $env:HF_HOME "hub"
$env:TRANSFORMERS_CACHE = Join-Path $env:HF_HOME "transformers"
$env:HF_DATASETS_CACHE = Join-Path $env:HF_HOME "datasets"
$env:TORCH_HOME = Join-Path $Cache "torch"
$env:PIP_CACHE_DIR = Join-Path $Cache "pip"
$env:PIP_NO_CACHE_DIR = "1"
$env:TMP = Join-Path $Cache "tmp"
$env:TEMP = $env:TMP
$env:WANDB_DIR = Join-Path $Cache "wandb"
$env:PYTHONDONTWRITEBYTECODE = "1"

foreach ($dir in @($env:HF_HOME, $env:HF_HUB_CACHE, $env:TRANSFORMERS_CACHE, $env:HF_DATASETS_CACHE, $env:TORCH_HOME, $env:PIP_CACHE_DIR, $env:TMP, $env:WANDB_DIR)) {
    New-Item -ItemType Directory -Force -Path $dir | Out-Null
}

Write-Host "所有缓存已指向: $Cache"
Write-Host "HF_HOME=$env:HF_HOME"
Write-Host "TORCH_HOME=$env:TORCH_HOME"
Write-Host "TMP=$env:TMP"
