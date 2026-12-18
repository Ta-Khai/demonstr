param([string]$Python = 'python', [Parameter(ValueFromRemainingArguments=$true)][string[]]$AppArgs)
$ErrorActionPreference = 'Stop'
Set-Location (Split-Path $PSScriptRoot -Parent)
$env:PYTHONDONTWRITEBYTECODE = '1'
$dataRoot = Join-Path $env:LOCALAPPDATA 'BearingDiagnostics'
& $Python run_app.py --data-root $dataRoot @AppArgs
exit $LASTEXITCODE
