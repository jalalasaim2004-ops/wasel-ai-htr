$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot
$Py = Join-Path $Root "htr_benchmark\.venv\Scripts\python.exe"
if (-not (Test-Path $Py)) {
    $Py = "python"
}
Write-Host "[Wasel AutoML] Using Python: $Py" -ForegroundColor Cyan
& $Py -X utf8 (Join-Path $PSScriptRoot "auto_pipeline.py") --mode benchmark
