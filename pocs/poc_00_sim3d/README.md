# `poc_00_sim3d` — 輕量純 Python 3D 場景模擬器

用於在無需安裝大型 3D 遊戲引擎前，快速測試與量化驗證 **模組 3（IPM 測距／Footprint）→ 模組 4A（盲區射線／隱性行人 `L`）→ 模組 5（T1/T2/T3 三級狀態機）→ HUD/BEV 視覺化**，並預留統一的 `FrameSource` 介面以便後續銜接 **CARLA 離線影片（Stage 2）** 與 **Android 手機串流／實拍（Stage 3）**。

---

## 快速啟動

於專案根目錄 `pedestrian_risk_system/` 執行：

### 1. 互動式 3D 雙視窗模擬器
```powershell
python -m pocs.poc_00_sim3d.run_sim --scenario 1_ghost_peek_t2
```
> 若環境安裝的是無頭版 OpenCV（如 `opencv-python-headless` 或無 Win32 GUI 支援），`--gui auto` 會自動切換為內建 **Tkinter + Pillow** 互動視窗（同時支援快捷鍵與上方按鈕）；亦可透過 `--gui tk` 或 `--gui cv2` 手動指定。

**快捷鍵說明：**
- `1` ～ `7`：切換 7 個預設驗證劇本
- `Space`：暫停／繼續；`.`：單幀步進；`R`：重置目前劇本
- `W` / `S`：增減自車車速（`±5 km/h`）
- `Q` / `E`：模擬車頭俯仰角晃動（`±0.5°`）
- `V`：切換「無車速／意圖模式（F6）」
- `K`：切換「無內參／降級幾何模式（F7）」
- `L`：顯示／隱藏下方 `FRAME LIST → WORLD STATE` 即時常駐列表展示面板
- `N`：切換像素偵測雜訊（`σ = 2px`）
- `Esc` / `X`：離開

### 2. 無頭自動驗證（跑完 7 個劇本並產出報表與截圖）
```powershell
python -m pocs.poc_00_sim3d.run_sim --headless --scenario all --save-screenshots pocs/poc_00_sim3d/output/screenshots --save-report pocs/poc_00_sim3d/output/sim_report.json --save-csv pocs/poc_00_sim3d/output/csv
```

---

## 內建 7 大驗證劇本（對齊 `docs/04_待驗證清單.md`）

| 編號 | 劇本名稱 | 對應清單項目 | 驗證重點 |
|---|---|---|---|
| `1` | `1_ghost_peek_t2` | `C1~C7` | 顯性 `P` 走入車後盲區 → `P → L` 倒數 → 走出接回 `ID`（0 ID switch）→ T1 `ALERT` |
| `2` | `2_curbside_blind_t3` | `D4`, `D6` | `d_lateral = 0.3m` 貼車道違停車，驗證區間速度閘 100% 報警 vs. 單點式漏報 |
| `3` | `3_dormant_away` | `C6` | 行人走入車後且往人行道／店面移動（`v · n_road <= 0`），`L` 轉為 `DORMANT` 不誤報 |
| `4` | `4_obstacle_corridor_t1` | `F5` | 自車走廊內靜止障礙物，不靠 `p_cross` 直接以 `TTC_obs <= 1.5s` 升紅燈 `ALERT` |
| `5` | `5_far_high_intent` | `F2` | 遠距高意圖（`p_cross = 0.85, TTC > 5s`）行人維持 `TRACK_WATCH`，零紅燈誤報 |
| `6` | `6_curb_occlusion_a3` | `A3` | 底部 28% 被路緣石遮擋，觸發尺寸先驗交叉校驗防呆取較近距離 |
| `7` | `7_slope_and_pitch_a2_a6` | `A2`, `A6` | 3% 路面坡度＋`±1°` 車頭俯仰晃動下量測 10–20m 核心區 IPM 測距誤差 |

---

## Android 手機鏡頭連線測試清單（Stage 3 預留入口）

`pocs/common/frame_source.py` 提供 `AndroidPhoneSource` 與 `RecordedVideoSource`：

1. **USB 連線方式**：
   - Android 14+ 原生「USB 網路攝影機（UVC）」或 DroidCam/Iriun 虛擬攝影機：
     ```powershell
     python -m pocs.poc_00_sim3d.run_sim --source android-usb --camera-id 0 --udp-port 5555
     ```
   - `adb forward` 串流網址模式（如 RTSP/MJPEG）：
     ```powershell
     python -m pocs.poc_00_sim3d.run_sim --source android-url --stream-url http://127.0.0.1:4747/video --udp-port 5555
     ```
2. **光學設定鐵律（務必於手機端固定，否則 IPM 測距會每幀漂移）**：
   - 關閉 **EIS 電子防手震**（否則光學中心 `(cx, cy)` 每幀跳動）。
   - 鎖定**主鏡頭（1x）**與**對焦於無限遠（Infinity）**，避免 Focus Breathing 改變 `fx, fy`。
   - 鎖定 **CFR 固定 30 FPS**（避免暗處自動降幀破壞時間窗）。
3. **選配 UDP JSON 遙測格式**（可由手機 Sensor Logger / 簡易背景服務經 USB `adb reverse` 送 GPS 車速與 IMU 俯仰角至 `--udp-port`）：
   ```json
   {"v_ego": 8.33, "pitch_deg": 0.4, "ts": 123.45}
   ```
