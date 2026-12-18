$ErrorActionPreference = 'Stop'
Set-Location (Split-Path $PSScriptRoot -Parent)
$projectRoot = (Get-Location).Path
$cli = Join-Path $projectRoot 'tools/arduino/arduino-cli.exe'
if (-not (Test-Path -LiteralPath $cli)) { throw 'Install the local Arduino CLI 1.6.0 under tools/arduino first. See firmware/README.md.' }
& $cli --config-file tools/arduino/config.yaml compile --fqbn esp32:esp32:esp32 --build-path build/firmware --output-dir firmware/build firmware/bearing_fifo_v2 *> logs/firmware-build.log
if ($LASTEXITCODE -ne 0) { Get-Content logs/firmware-build.log -Tail 60; throw 'Firmware compile failed' }
$version = & $cli version
@{scope='Compile only; no device opened or flashed; assumed classic dual-core ESP32';cli=$version;core='esp32:esp32@3.3.13';fqbn='esp32:esp32:esp32';source_sha256=(Get-FileHash firmware/bearing_fifo_v2/bearing_fifo_v2.ino).Hash;output=@(Get-ChildItem firmware/build -File | ForEach-Object { @{file=$_.Name;sha256=(Get-FileHash -LiteralPath $_.FullName).Hash} })} | ConvertTo-Json -Depth 5 | Set-Content docs/firmware-build.json -Encoding utf8
Get-Content logs/firmware-build.log -Tail 12
