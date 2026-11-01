# ============================================================
# 環境適配腳本 (Environment Auto-Detection & Setup)
# 專案: pedestrian_risk_system 行人意外風險預測系統
# 用法: 在專案根目錄開 PowerShell 執行  .\setup_env.ps1
#
# 功能:
#   1. 自動掃描本機所有 Python, 挑出「能跑 CUDA 的 torch」的環境
#   2. 有 CUDA 環境 → 直接借用 (不重複安裝, 零下載)
#      沒有         → 自動建專案內 venv 並安裝 torch CUDA 版
#   3. 補齊其餘依賴 (ultralytics/opencv/pyyaml)
#   4. 寫入 .env_detected.json 記錄選擇, 之後執行可自動讀取
#   5. 結尾跑煙霧測試驗證整條管線可用
# ============================================================
$ErrorActionPreference = "Continue"
$root = $PSScriptRoot
$marker = Join-Path $root ".env_detected.json"

Write-Host "=== 行人動向預測 PoC 環境適配 ===" -ForegroundColor Cyan

# ---------- 掃描候選 Python ----------
$candidates = @()
try { $candidates += (py -0p 2>$null | Select-String -Pattern '\S+python\.exe' -AllMatches).Matches.Value } catch {}
$paths = @(
  "$env:LOCALAPPDATA\Programs\Python\*\python.exe",
  "C:\Python*\python.exe",
  "$env:USERPROFILE\anaconda3\python.exe",
  "$env:USERPROFILE\miniconda3\python.exe"
)
foreach ($p in $paths) { Get-Item $p -ErrorAction SilentlyContinue | ForEach-Object { $candidates += $_.FullName } }
$venvPy = Join-Path $root "venv\Scripts\python.exe"
if (Test-Path $venvPy) { $candidates = @($venvPy) + $candidates }
$candidates = $candidates | Sort-Object -Unique

Write-Host "找到 $($candidates.Count) 個候選 Python, 逐一檢測 torch+CUDA..."

$best = $null
foreach ($py in $candidates) {
  $ver = & $py -c "import sys; print(f'{sys.version_info.major}.{sys.version_info.minor}')" 2>$null
  if (-not $ver) { continue }
  if ([version]$ver -lt [version]"3.8") { Write-Host "  [$py] Python $ver 太舊, 跳過" -ForegroundColor DarkGray; continue }
  $info = & $py -c "import torch, json; print(json.dumps({'v':torch.__version__,'cuda':torch.cuda.is_available()}))" 2>$null
  if (-not $info) { Write-Host "  [Python $ver] 無 torch" -ForegroundColor DarkGray; continue }
  $j = $info | ConvertFrom-Json
  if ($j.cuda) {
    Write-Host "  [Python $ver] torch $($j.v) + CUDA OK  <- 入選" -ForegroundColor Green
    if (-not $best) { $best = @{ py = $py; torch = $j.v; fresh = $false } }
  } else {
    Write-Host "  [Python $ver] torch $($j.v) 僅 CPU" -ForegroundColor DarkGray
  }
}

# ---------- 決策: 借用 vs 自建 ----------
if ($best) {
  Write-Host "`n採用現成 CUDA 環境: $($best.py) (torch $($best.torch))" -ForegroundColor Green
  Write-Host "  -> 不重複安裝, 省下 ~2.5GB 下載" -ForegroundColor Green
} else {
  Write-Host "`n本機沒有任何 CUDA-capable torch, 自動建立專案 venv..." -ForegroundColor Yellow
  $basePy = $null
  foreach ($py in $candidates) {
    $ver = & $py -c "import sys; print(f'{sys.version_info.major}.{sys.version_info.minor}')" 2>$null
    if ($ver -and [version]$ver -ge [version]"3.9" -and [version]$ver -le [version]"3.12") { $basePy = $py; break }
  }
  if (-not $basePy) { $basePy = "py -3.10" }
  if ($basePy -match '^py ') { Invoke-Expression "$basePy -m venv `"$root\venv`"" }
  else { & $basePy -m venv (Join-Path $root "venv") }
  $vpip = Join-Path $root "venv\Scripts\pip.exe"
  & $vpip install --quiet --upgrade pip
  Write-Host "  安裝 torch 2.6+cu124 (約 2.5GB, 視網速 5-15 分鐘)..." -ForegroundColor Yellow
  & $vpip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
  & $vpip install -r (Join-Path $root "requirements.txt")
  $best = @{ py = $venvPy; torch = "2.6.0+cu124"; fresh = $true }
}

# ---------- 補齊其餘依賴 (借用環境也可能缺 ultralytics) ----------
& $best.py -c "import ultralytics, cv2, yaml" 2>$null
if ($LASTEXITCODE -ne 0) {
  Write-Host "補裝專案依賴 (ultralytics/opencv/pyyaml)..." -ForegroundColor Yellow
  & $best.py -m pip install --quiet ultralytics opencv-python pyyaml
}

# ---------- 記錄選擇 ----------
@{ python = $best.py; torch = $best.torch; created_venv = $best.fresh; detected_at = (Get-Date -Format "yyyy-MM-dd HH:mm") } |
  ConvertTo-Json | Set-Content $marker -Encoding UTF8
Write-Host "`n已記錄環境選擇 -> .env_detected.json" -ForegroundColor Cyan

# ---------- 煙霧測試 ----------
Write-Host "`n=== 煙霧測試 ===" -ForegroundColor Cyan
$test = @'
import torch, sys, os
sys.path.insert(0, "pocs/poc_01_stgcn")
from models.stgcn import STGCN
from models.head import PedestrianPredictionHead
print("torch", torch.__version__, "| CUDA:", torch.cuda.is_available())
dev = "cuda" if torch.cuda.is_available() else "cpu"
m = STGCN().to(dev).eval()
x = torch.randn(2,3,20,17,2, device=dev)
with torch.no_grad(): feat = m(x)
h = PedestrianPredictionHead(feat.shape[1]).to(dev)
out = h(feat, return_dict=True)
print("STGCN+head OK:", tuple(out["intent"].shape), tuple(out["traj"].shape))
print("環境就緒")
'@
Set-Content -Path (Join-Path $root "_smoke_test.py") -Value $test -Encoding UTF8
Push-Location $root
& $best.py "_smoke_test.py"
$ok = $LASTEXITCODE -eq 0
Pop-Location
Remove-Item (Join-Path $root "_smoke_test.py") -ErrorAction SilentlyContinue

if ($ok) {
  Write-Host "`n完成! 跑 demo:" -ForegroundColor Green
  Write-Host ("  & `"{0}`" pocs\poc_01_stgcn\pipeline\demo_dual.py --video data\sample_videos\yongedundas_scramble.webm --output output_demo.mp4" -f $best.py) -ForegroundColor Green
} else {
  Write-Host "煙霧測試失敗, 請檢查上方錯誤訊息" -ForegroundColor Red
}
