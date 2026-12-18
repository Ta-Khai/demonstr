param([string]$Python = 'python', [string]$WorkRoot = '')
$ErrorActionPreference = 'Stop'
Set-Location (Split-Path $PSScriptRoot -Parent)
$projectRoot = (Get-Location).Path
if (-not $WorkRoot) { $WorkRoot = Join-Path $env:TEMP ('BearingDiagnostics-build-' + [guid]::NewGuid().ToString('N')) }
New-Item -ItemType Directory -Force $WorkRoot | Out-Null
$WorkRoot = (Resolve-Path -LiteralPath $WorkRoot).Path
$env:PYTHONDONTWRITEBYTECODE = '1'
$env:PYTHONPYCACHEPREFIX = Join-Path $WorkRoot 'pycache'
$env:PYINSTALLER_CONFIG_DIR = Join-Path $WorkRoot 'pyinstaller-cache'
& $Python -m scripts.submission_provenance
if ($LASTEXITCODE -ne 0) { throw 'Provenance failed' }
$version = & $Python -c 'from app import __version__; print(__version__)'
$releaseBase = Join-Path $projectRoot ('dist/' + $version)
$releaseDir = Join-Path $releaseBase 'BearingDiagnostics'
& $Python -m PyInstaller --noconfirm --onedir --windowed --name BearingDiagnostics --distpath $releaseBase --workpath (Join-Path $WorkRoot 'pyinstaller') --specpath $WorkRoot --paths $projectRoot --add-data "$projectRoot/configs;configs" --add-data "$projectRoot/docs/build-info.json;." --collect-all pywt --exclude-module pandas --exclude-module sklearn --exclude-module matplotlib --exclude-module tkinter --exclude-module pytest --exclude-module PySide6.QtWebEngineCore --exclude-module PySide6.QtWebEngineWidgets --exclude-module PySide6.QtPdf run_app.py *> (Join-Path $WorkRoot 'build.log')
if ($LASTEXITCODE -ne 0) { Get-Content (Join-Path $WorkRoot 'build.log') -Tail 60; throw 'Build failed' }
& $Python -m scripts.bundle_native
if ($LASTEXITCODE -ne 0) { throw 'Native dependency bundling failed' }
& $Python -m scripts.bundle_licenses
if ($LASTEXITCODE -ne 0) { throw 'License bundling failed' }
& $Python -m scripts.trim_submission_runtime
if ($LASTEXITCODE -ne 0) { throw 'Runtime asset trim failed' }
Copy-Item README.md $releaseDir/README.md -Force
Copy-Item docs/PROVENANCE.json $releaseDir/PROVENANCE.json -Force
Copy-Item -Recurse -Force configs $releaseDir/
New-Item -ItemType Directory -Force $releaseDir/docs | Out-Null
Copy-Item docs/USER_GUIDE.md,docs/MODEL_ALIGNMENT.md,docs/SCHEMAS.md,docs/PROTOCOL.md $releaseDir/docs/ -Force
Copy-Item -Recurse -Force docs/schemas $releaseDir/docs/
Copy-Item -Recurse -Force docs/proposed_reference $releaseDir/docs/
Get-FileHash $releaseDir/BearingDiagnostics.exe | Format-List
Write-Output "Build scratch/logs: $WorkRoot"
