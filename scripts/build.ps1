$ErrorActionPreference = 'Stop'
Set-Location (Split-Path $PSScriptRoot -Parent)
$projectRoot = (Get-Location).Path
New-Item -ItemType Directory -Force (Join-Path $projectRoot 'logs') | Out-Null
$releaseVersion = & ./.venv/Scripts/python.exe -c 'from app import __version__; print(__version__)'
$releaseBase = Join-Path $projectRoot ('dist/' + $releaseVersion)
$releaseDir = Join-Path $releaseBase 'BearingDiagnostics'
$env:PYINSTALLER_CONFIG_DIR = Join-Path $projectRoot 'build/pyinstaller-cache'
& ./.venv/Scripts/python.exe -m scripts.provenance
if ($LASTEXITCODE -ne 0) { throw 'Provenance generation failed' }
& ./.venv/Scripts/python.exe -m PyInstaller --noconfirm --onedir --windowed --name BearingDiagnostics --distpath $releaseBase --workpath build/pyinstaller-0.5.0 --specpath build/integration-0.5.0 --paths $projectRoot --add-data "$projectRoot/configs;configs" --add-data "$projectRoot/checkpoints/rig_extra_trees_v1;checkpoints/rig_extra_trees_v1" --add-data "$projectRoot/esp32_capture_921600.txt;examples" --add-data "$projectRoot/docs/build-info.json;." --collect-all pywt --exclude-module pandas --exclude-module sklearn --exclude-module matplotlib --exclude-module tkinter --exclude-module pytest --exclude-module PySide6.QtWebEngineCore --exclude-module PySide6.QtWebEngineWidgets --exclude-module PySide6.QtPdf run_app.py *> logs/build-0.5.0.log
if ($LASTEXITCODE -ne 0) { Get-Content logs/build-0.5.0.log -Tail 80; throw 'Build failed' }
& ./.venv/Scripts/python.exe -m scripts.bundle_native
if ($LASTEXITCODE -ne 0) { throw 'Torchvision native extension bundling failed' }
if (Test-Path README.md) { Copy-Item README.md $releaseDir/README.md -Force }
Copy-Item docs/PROVENANCE.json $releaseDir/PROVENANCE.json -Force
Copy-Item -Recurse -Force configs $releaseDir/
New-Item -ItemType Directory -Force $releaseDir/docs | Out-Null
@('USER_GUIDE.md','VALIDATION.md','PROTOCOL.md','SCHEMAS.md','ACCEPTANCE_GATES.md','RESEARCH_VALIDATION.md') | ForEach-Object { $docPath = Join-Path 'docs' $_; if (Test-Path $docPath) { Copy-Item -LiteralPath $docPath -Destination $releaseDir/docs/ -Force } }
Copy-Item -Recurse -Force docs/schemas $releaseDir/docs/
& ./.venv/Scripts/python.exe -m scripts.bundle_licenses
if ($LASTEXITCODE -ne 0) { throw 'License bundling failed' }
Get-FileHash $releaseDir/BearingDiagnostics.exe | Format-List
