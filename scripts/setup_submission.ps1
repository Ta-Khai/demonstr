param([string]$Environment = '')
$ErrorActionPreference = 'Stop'
Set-Location (Split-Path $PSScriptRoot -Parent)
if (-not $Environment) { $Environment = Join-Path $env:LOCALAPPDATA 'BearingDiagnostics-dev' }
python -m venv $Environment
if ($LASTEXITCODE -ne 0) { throw 'Environment creation failed' }
& (Join-Path $Environment 'Scripts/python.exe') -m pip install -r requirements-lock.txt
if ($LASTEXITCODE -ne 0) { throw 'Dependency installation failed' }
Write-Output ('Interpreter: ' + (Join-Path $Environment 'Scripts/python.exe'))
