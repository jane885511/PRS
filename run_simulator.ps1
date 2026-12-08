# ============================================================
# 行人風險預測系統 — 模擬器一鍵啟動腳本 (SIL Testbed Launcher)
# 用法:
#   .\run_simulator.ps1                 # 開啟互動式功能選單
#   .\run_simulator.ps1 -Mode city      # 可操駕 3D 模擬城市 (手動駕駛)
#   .\run_simulator.ps1 -Mode city-auto # 可操駕 3D 模擬城市 (自動駕駛示範)
#   .\run_simulator.ps1 -Mode sim3d     # 7 劇本互動驗證模擬器
#   .\run_simulator.ps1 -Mode headless-sim3d
#   .\run_simulator.ps1 -Mode headless-city --steps 20
#   .\run_simulator.ps1 -Mode test
# ============================================================

param(
    [string]$Mode = "",
    [Parameter(ValueFromRemainingArguments = $true)]
    [string[]]$ExtraArgs = @()
)

$ErrorActionPreference = "Continue"
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8
[Console]::InputEncoding = [System.Text.Encoding]::UTF8

function Resolve-SimulatorPython {
    param([string]$RootDir)

    $candidates = New-Object System.Collections.Generic.List[string]

    $envMarker = Join-Path $RootDir ".env_detected.json"
    if (Test-Path $envMarker) {
        try {
            $envData = Get-Content $envMarker -Raw -Encoding UTF8 | ConvertFrom-Json
            if ($envData.python) {
                $candidates.Add([string]$envData.python)
            }
        }
        catch {
            # Ignore malformed marker and fall back to other candidates
        }
    }

    $candidates.Add((Join-Path $RootDir "venv\Scripts\python.exe"))
    $candidates.Add((Join-Path $RootDir ".venv\Scripts\python.exe"))

    foreach ($cmdName in @("python", "py")) {
        $cmd = Get-Command $cmdName -ErrorAction SilentlyContinue
        if ($cmd -and $cmd.Source) {
            $candidates.Add($cmd.Source)
        }
    }

    $seen = @{}
    foreach ($cand in $candidates) {
        if ([string]::IsNullOrWhiteSpace($cand) -or $seen.ContainsKey($cand)) {
            continue
        }
        $seen[$cand] = $true
        if (-not (Test-Path $cand)) {
            continue
        }
        try {
            & $cand -c "import cv2, numpy, yaml, PIL" 2>$null
            if ($LASTEXITCODE -eq 0) {
                return $cand
            }
        }
        catch {
            # Try next candidate
        }
    }
    return $null
}

function Show-Menu {
    Write-Host ""
    Write-Host "============================================================" -ForegroundColor Cyan
    Write-Host "  Pedestrian Risk System - SIL 模擬器啟動選單" -ForegroundColor Cyan
    Write-Host "============================================================" -ForegroundColor Cyan
    Write-Host "  [1] city           互動式 3D 模擬城市 (WASD/方向鍵手動操駕)"
    Write-Host "  [2] city-auto      互動式 3D 模擬城市 (自動駕駛巡航示範)"
    Write-Host "  [3] sim3d          7 劇本互動驗證模擬器 (Scene 1..7)"
    Write-Host "  [4] headless-sim3d 無頭執行 7 劇本自動化驗證 (輸出 PASS/FAIL)"
    Write-Host "  [5] headless-city  無頭自動駕駛城市並輸出截圖"
    Write-Host "  [6] test           執行完整單元與整合測試 (unittest)"
    Write-Host "  [Q] 離開"
    Write-Host "============================================================" -ForegroundColor Cyan
}

$script:LastRunCode = 0

function Invoke-SimulatorMode {
    param(
        [string]$PythonExe,
        [string]$SelectedMode,
        [string[]]$PassArgs
    )

    Write-Host "[Launcher] Python: $PythonExe" -ForegroundColor DarkGray
    Write-Host "[Launcher] Mode  : $SelectedMode" -ForegroundColor Green

    switch ($SelectedMode) {
        "city" {
            & $PythonExe -m pocs.poc_00_city_drive.run_city @PassArgs
            $script:LastRunCode = $LASTEXITCODE
        }
        "city-auto" {
            & $PythonExe -m pocs.poc_00_city_drive.run_city --autopilot @PassArgs
            $script:LastRunCode = $LASTEXITCODE
        }
        "sim3d" {
            & $PythonExe -m pocs.poc_00_sim3d.run_sim @PassArgs
            $script:LastRunCode = $LASTEXITCODE
        }
        "headless-sim3d" {
            & $PythonExe -m pocs.poc_00_sim3d.run_sim --headless --scenario all @PassArgs
            $script:LastRunCode = $LASTEXITCODE
        }
        "headless-city" {
            & $PythonExe -m pocs.poc_00_city_drive.run_city --headless --steps 110 --autopilot --spawn-ghost-at 5 --save-screenshots pocs/poc_00_city_drive/output/screenshots @PassArgs
            $script:LastRunCode = $LASTEXITCODE
        }
        "test" {
            & $PythonExe -m unittest discover -s tests -v @PassArgs
            $script:LastRunCode = $LASTEXITCODE
        }
        default {
            Write-Host "[ERROR] 不支援的模式: '$SelectedMode'" -ForegroundColor Red
            Write-Host "可用模式: city, city-auto, sim3d, headless-sim3d, headless-city, test" -ForegroundColor Yellow
            $script:LastRunCode = 2
        }
    }
}

Push-Location $PSScriptRoot
try {
    $py = Resolve-SimulatorPython -RootDir $PSScriptRoot
    if (-not $py) {
        Write-Host "[ERROR] 找不到可用的 Python 環境 (需具備 cv2, numpy, yaml, PIL)。" -ForegroundColor Red
        Write-Host "請先建立虛擬環境或執行 .\setup_env.ps1 / 安裝 requirements.txt 依賴後再試一次。" -ForegroundColor Yellow
        exit 1
    }

    if (-not [string]::IsNullOrWhiteSpace($Mode)) {
        $selected = $Mode.Trim().ToLowerInvariant()
        Invoke-SimulatorMode -PythonExe $py -SelectedMode $selected -PassArgs $ExtraArgs
        exit $script:LastRunCode
    }

    while ($true) {
        Show-Menu
        $rawChoice = Read-Host "請選擇模式 [1-6 或 Q]"
        if ($null -eq $rawChoice) {
            break
        }
        $choice = $rawChoice.Trim().ToLowerInvariant()
        switch ($choice) {
            "1" { $selected = "city" }
            "2" { $selected = "city-auto" }
            "3" { $selected = "sim3d" }
            "4" { $selected = "headless-sim3d" }
            "5" { $selected = "headless-city" }
            "6" { $selected = "test" }
            "q" { exit 0 }
            "quit" { exit 0 }
            "exit" { exit 0 }
            default { $selected = $choice }
        }

        Invoke-SimulatorMode -PythonExe $py -SelectedMode $selected -PassArgs $ExtraArgs
        Write-Host ""
        if ($selected -eq "headless-city" -and $script:LastRunCode -eq 0) {
            Write-Host "[Launcher] 截圖輸出目錄: pocs\poc_00_city_drive\output\screenshots" -ForegroundColor Cyan
        }
        $color = if ($script:LastRunCode -eq 0) { "Green" } else { "Red" }
        Write-Host "[Launcher] 執行結束 (ExitCode: $script:LastRunCode)" -ForegroundColor $color
        $pauseInput = Read-Host "執行完成，按 Enter 返回選單"
        if ($null -eq $pauseInput) {
            break
        }
    }

    exit 0
}
finally {
    Pop-Location
}
