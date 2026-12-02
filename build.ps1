# Build the bot into a single Windows exe.
#   .\build.ps1
# Output: dist\ClashRoyaleBot.exe

$ErrorActionPreference = "Stop"
$py = ".\.venv\Scripts\python.exe"

if (-not (Test-Path "models\units_tiles.onnx")) {
    Write-Host "models missing; fetching..."
    & $py tools\fetch_models.py
}

Write-Host "running selftest..."
& $py tools\selftest.py | Out-Null
if ($LASTEXITCODE -ne 0) { throw "selftest failed" }

Write-Host "building exe..."
& $py -m PyInstaller `
    --noconfirm --clean --onefile --windowed `
    --name ClashRoyaleBot `
    --icon "assets\icon.ico" `
    --collect-all onnxruntime `
    --collect-all webview `
    --hidden-import clr `
    --hidden-import bot.netscan `
    --hidden-import bot.guard `
    --exclude-module scipy `
    --exclude-module matplotlib `
    --exclude-module pandas `
    --exclude-module torch `
    --exclude-module torchgen `
    --exclude-module torchvision `
    --exclude-module onnx `
    --exclude-module onnxscript `
    --exclude-module tkinter `
    --exclude-module PyQt5 `
    --exclude-module PyQt6 `
    --exclude-module PySide2 `
    --exclude-module PySide6 `
    --exclude-module IPython `
    --exclude-module pytest `
    --add-data "models;models" `
    --add-data "data;data" `
    --add-data "ui;ui" `
    --add-data "config.json;." `
    --add-data "version.json;." `
    --add-data "changelog.json;." `
    main.py

if ($LASTEXITCODE -ne 0) { throw "pyinstaller failed" }
Write-Host "done: dist\ClashRoyaleBot.exe"
