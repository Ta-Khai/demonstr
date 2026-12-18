$ErrorActionPreference = 'Stop'
Set-Location (Split-Path $PSScriptRoot -Parent)
& ./.venv/Scripts/python.exe -m pytest -q tests --basetemp=build/pytest-tmp --junitxml=docs/test-results.xml
exit $LASTEXITCODE
