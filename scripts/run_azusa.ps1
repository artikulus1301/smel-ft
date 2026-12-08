# Полный конвейер обучения Азусы (Qwen3.6-35B-A3B + Azusa_ShirayukiV6) в SMEL FT.
# Окружение: sparse_moe_lora\.venv (torch 2.11+cu128, transformers 5.17, triton-windows, flash-linear-attention).
# Запуск:  powershell -ExecutionPolicy Bypass -File scripts\run_azusa.ps1 [-L 20] [-SkipTo pack]
#   -L       слой среза (по умолчанию берётся из configs/selection_azusa.yaml; для стадий после select)
#   -SkipTo  начать с указанной стадии: probe|select|cache|pack|smoke|train|eval|merge|export

param(
  [int]$L = 0,
  [string]$SkipTo = "probe"
)
$ErrorActionPreference = "Stop"
$PY  = "C:\Users\Lenovo\OneDrive\Desktop\Leto\sparse_moe_lora\.venv\Scripts\python.exe"
$ROOT = "C:\Users\Lenovo\OneDrive\Desktop\Leto\smel-ft"
$CFG  = "configs/azusa.local.yaml"
$BASE_GGUF = "C:/smel_data/gguf_base/Huihui-Qwen3.6-35B-A3B-abliterated-ggml-model-Q3_K.gguf"
$IMATRIX   = "C:/smel_data/imatrix/imatrix_unsloth.gguf_file"
Set-Location $ROOT

$order = @("probe","select","cache","pack","smoke","train","eval","merge","export")
$started = $false

function Run($stage, [string[]]$argv) {
  $script:started = $true
  Write-Host "`n===== $stage =====" -ForegroundColor Cyan
  & $PY @argv
  if ($LASTEXITCODE -ne 0) { throw "стадия '$stage' завершилась с кодом $LASTEXITCODE" }
}

# L из selection, если не задан вручную
if ($L -le 0 -and (Test-Path "configs/selection_azusa.yaml")) {
  $L = [int]((Select-String -Path "configs/selection_azusa.yaml" -Pattern '^L:\s*(\d+)').Matches[0].Groups[1].Value)
}
$TAG = "L$L"
$ADAPTER = "artifacts/azusa/adapter_$TAG"

foreach ($s in $order) {
  if ($s -eq $SkipTo) { $started = $true }
  if (-not $started) { continue }
  switch ($s) {
    "probe"  { Run "probe"        @("scripts/probe.py",          "--config", $CFG) }
    "select" { Run "select"       @("scripts/select_experts.py", "--config", $CFG) ; $L = [int]((Select-String -Path "configs/selection_azusa.yaml" -Pattern '^L:\s*(\d+)').Matches[0].Groups[1].Value); $TAG="L$L"; $ADAPTER="artifacts/azusa/adapter_$TAG" }
    "cache"  { Run "cache"        @("scripts/cache.py",          "--config", $CFG, "--L", "$L") }
    "pack"   { Run "pack"         @("scripts/pack.py",           "--config", $CFG) }
    "smoke"  { Run "train(smoke)" @("scripts/train.py",          "--config", $CFG, "--max-steps", "5") }
    "train"  { Run "train"        @("scripts/train.py",          "--config", $CFG, "--resume") }
    "eval"   { Run "eval"         @("scripts/eval.py",           "--config", $CFG, "--adapter", $ADAPTER) }
    "merge"  { Run "merge"        @("scripts/merge.py",          "--config", $CFG, "--adapter", $ADAPTER, "--out", "C:/smel_data/work_azusa/merged_$TAG", "--verify") }
    "export" { Run "export_gguf"  @("scripts/export_gguf.py",    "--config", $CFG, "--adapter", $ADAPTER, "--base-gguf", $BASE_GGUF, "--imatrix", $IMATRIX) }
  }
}
Write-Host "`nГотово. Адаптер: $ADAPTER; GGUF: C:/smel_data/work_azusa/gguf" -ForegroundColor Green
