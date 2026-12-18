# Explicit developer tool download; never invoked by the desktop runtime.
$ErrorActionPreference = 'Stop'
Set-Location (Split-Path $PSScriptRoot -Parent)
$projectRoot = (Get-Location).Path
New-Item -ItemType Directory -Force tools/arduino | Out-Null
if (-not (Test-Path tools/arduino/arduino-cli.exe)) {
    Invoke-WebRequest -Uri 'https://downloads.arduino.cc/arduino-cli/arduino-cli_1.6.0_Windows_64bit.zip' -OutFile tools/arduino/cli.zip
    Expand-Archive -LiteralPath tools/arduino/cli.zip -DestinationPath tools/arduino -Force
}
@{directories=@{data=(Join-Path $projectRoot 'tools/arduino/data');downloads=(Join-Path $projectRoot 'tools/arduino/downloads');user=(Join-Path $projectRoot 'tools/arduino/user')};board_manager=@{additional_urls=@('https://espressif.github.io/arduino-esp32/package_esp32_index.json')}} | ConvertTo-Json -Depth 5 | Set-Content tools/arduino/config.yaml -Encoding utf8
& ./tools/arduino/arduino-cli.exe --config-file tools/arduino/config.yaml core update-index
if ($LASTEXITCODE -ne 0) { throw 'Arduino index download failed' }
& ./tools/arduino/arduino-cli.exe --config-file tools/arduino/config.yaml core install esp32:esp32@3.3.13
if ($LASTEXITCODE -ne 0) { throw 'ESP32 core installation failed; rerun to use cached downloads' }
