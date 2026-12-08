# 05｜開發路線圖與畢業追蹤（ROADMAP）

本文件說明整個系統**從概念設計到實車展示**的六個里程碑（`M0` ～ `M5`）。  
核心原則很簡單：**先用輕量模擬把數學與預警邏輯測透，再接上真 AI 模型，最後才用 CARLA 擬真場景與 Android 實拍驗收，通過一項就讓一個模組正式「畢業」進 `src/`。**

---

## 一、一頁看懂目前進度

| 里程碑 | 代號 | 白話目標 | 目前狀態 | 接下來要做什麼 |
|---|---|---|---|---|
| **M0** | `v0.1-docs` | 定好 6 大模組規格書＋驗證好 ST-GCN 過街意圖模型 | ✅ **已完成** | — |
| **M1** | `v0.2-sim3d` | 用純 Python 3D 模擬器，把測距、盲區、隱性行人 `L`、T1/T2/T3 預警全數打通並通過自動化測試 | ✅ **已完成** | 可用互動視窗直接實測 7 種情境 |
| **M2** | `v0.3-perception-bridge` | 把現有 YOLO + ST-GCN 封裝好，接進與模擬器同一套下游管線 | 👉 **下一步** | 封裝 `detector`、校準 `E1` 門檻、串接 `SimRiskPipeline` |
| **M3** | `v0.4-carla-eval` | 用 CARLA 離線錄製 30+ 段擬真危險影片＋真值，跑端到端量化驗收 | ⬜ 待開始 | 通過門檻後，將幾何、追蹤、`L` 與風險模組畢業進 `src/` |
| **M4** | `v0.5-android-real` | 接上 Android 手機鏡頭（USB/實拍），完成棋盤格校準與台灣巷弄實測 | ⬜ 待開始 | 補齊 `A1/A6/E6`，將感知與 ST-GCN 畢業進 `src/` |
| **M5** | `v1.0-demo` | 四執行緒即時加速＋完整 HUD/BEV 輸出＋結案 Demo | ⬜ 待開始 | 串成 `src/pipeline.py` 交付 |

---

## 二、核心推進策略：三階段驗證 × 統一 `FrameSource`（方案 C）

為了避免每換一種影像來源（模擬器 → CARLA 影片 → 手機實拍）就要重寫下游演算法，系統最前端統一抽象為 [FrameSource](../pocs/common/frame_source.py) 介面，讓不同來源餵進**完全同一套測距與預警引擎**：

```text
統一輸入層 FrameSource
  ├── Stage 1 [已完成] Sim3DSource         （純 Python 3D 模擬器 + 射線遮蔽 + 精確真值）
  ├── Stage 2 [待開始] RecordedVideoSource （CARLA 離線 1080p MP4 + GT JSON）
  └── Stage 3 [待開始] AndroidPhoneSource  （Android USB UVC / ADB 串流 / 實拍 + GPS/IMU）
          │
          ▼
共用下游核心管線：模組 3 測距 → 模組 4A 盲區/L → 模組 5 風險狀態機 → HUD / BEV
```

> **為什麼分 `pocs/`（實驗區）與 `src/`（正式區）？**  
> - `pocs/` 通過 **Stage 1 模擬器驗證**，代表「幾何公式、狀態機、防呆與退化邏輯正確」。  
> - 要正式畢業進入 [src/](../src/README.md)，還必須補過 **Stage 2 / Stage 3 的真實感知（YOLO + ST-GCN）與 [04_待驗證清單.md](04_待驗證清單.md) 實測門檻**；且規定**一次只畢業一個模組**（Commit 格式：`畢業：<模組名>`），避免整批整合出錯難以定位。

---

## 三、分階段里程碑詳解（`M0` ～ `M5`）

### M0｜`v0.1-docs` ✅ — 規格基線與 ST-GCN 預先驗證
- **完成了什麼**：
  - 確立倉庫分層架構與 [01_系統架構與模組規格.md](01_系統架構與模組規格.md) ～ [04_待驗證清單.md](04_待驗證清單.md) 全套工程規格。
  - 納管 [poc_01_stgcn](../pocs/poc_01_stgcn/README.md)：完成 JAAD 訓練與驗證（Test AUC `0.840` / Val AUC `0.887`、`H1` 跨 split Video ID 零洩漏已驗證）。

---

### M1｜`v0.2-sim3d` ✅ — Stage 1：純 Python 3D 模擬器與下游核心 PoC 閉環
在還沒有真實相機標定與 CARLA 影片前，先用純 Python 把原本 0% 的模組 3、4A、5 與 HUD/BEV 全部實作並測通：

- **已完成資產**：
  - **預設參數與契約**：[configs/risk.yaml](../configs/risk.yaml)、[configs/camera_sim.yaml](../configs/camera_sim.yaml)、[contracts.py](../pocs/common/contracts.py) 與 [frame_source.py](../pocs/common/frame_source.py)（含 `RecordedVideoSource` 與 `AndroidPhoneSource`）。
  - **模組 3 幾何測距**：[poc_02_geometry](../pocs/poc_02_geometry/)（`PinholeIPM`、尺寸先驗防呆、圖像邊界裁切保護、2.5D `footprint` 與凸多邊形 IoU）。
  - **模組 4A-1 盲區與 T3**：[poc_03_shadow](../pocs/poc_03_shadow/)（30m 盲區射線、車道側轉角 `C`、T3 雙向速度區間閘、無內參 2D 扇區）。
  - **模組 2 升級＋4A-2 隱性行人 `L`**：[poc_04_latent](../pocs/poc_04_latent/)（`ObstacleTracker`、`75` 幀長記憶 `EnhancedPedestrianTracker`、遮蔽前清潔速度隔離、障礙物相對座標錨定 `ΔL0`、出口點 `E` 與 `t_exit` 倒數、`DORMANT` 方向閘）。
  - **模組 5 風險狀態機**：[poc_05_risk](../pocs/poc_05_risk/)（T1/T2/T3 嚴格優先序、遲滯防抖＋`1.0s` 冷卻、無車速意圖模式、無內參降級模式、`state_log.csv` 紀錄器）。
  - **輕量 3D 模擬器**：[poc_00_sim3d](../pocs/poc_00_sim3d/README.md)（左窗 3D 透視＋HUD、右窗 BEV 真值雷達，自動支援無頭 OpenCV 下的 Tkinter + Pillow 互動視窗）。
- **自動化驗證實績**：
  - `tests/` 全套 **23 / 23 項** 單元與端到端測試通過。
  - 無頭 7 大驗證劇本全數通過（含鬼探頭 `E` 誤差 `0.25m`、`t_exit` 誤差 `0.01s`、`0` 次 ID switch；貼車道 `d_lateral=0.3m` 區間閘 100% 檢出對照單點式漏報；路緣石遮擋與 3% 坡度防呆）。
- **馬上試跑指令**（於倉庫根目錄執行）：
  ```powershell
  # 1. 跑全套自動化測試（約 2 秒）
  python -m unittest discover -s tests -v

  # 2. 開啟互動式 3D 雙視窗模擬器（支援 1-7 鍵切換劇本與即時調車速/俯仰角）
  python -m pocs.poc_00_sim3d.run_sim --scenario 1_ghost_peek_t2
  ```

---

### M2｜`v0.3-perception-bridge` 👉 下一步 — 接通真 YOLO / ST-GCN 上游
- **白話目標**：現在模擬器是用「模擬偵測框與骨架」餵給下游；這一步要把 [poc_01_stgcn](../pocs/poc_01_stgcn/README.md) 真正的大腦（`YOLO11n-pose` + `YOLO11n` + `ST-GCN`）接進來，讓系統能處理真實影像像素。
- **必做清單**：
  1. **封裝乾淨感知模組**：整理模組 1 偵測器（修正奇數幀車輛快取遺失、自車引擎蓋左界 `0.25*W` 筆誤、加上 `bbox_h >= 118px` 身高尺寸閘 `E3`）。
  2. **意圖門檻拍板（`E1`）**：於 JAAD Val 集繪製 PR Curve，校準 `p_cross` 高門檻使 `Precision >= 0.85`。
  3. **橋接管線**：將真實 YOLO 偵測＋ST-GCN 輸出（`p_cross` 與 16 幀軌跡）填入 `PedDetection` / `ObjDetection`，直接串入 `SimRiskPipeline`（之後 CARLA 與手機鏡頭即可一鍵通用）。

---

### M3｜`v0.4-carla-eval` — Stage 2：CARLA 離線擬真劇本驗收與核心模組畢業
- **為什麼採「離線錄製」**：考量主機為 **RTX 2070 (8GB)**，不要同時開 CARLA 與雙 YOLO；先用 CARLA Python API 錄好 1080p MP4＋每幀相機外參／車速／3D 真值 JSON，關閉 CARLA 後再用 `RecordedVideoSource` 餵進完整管線。
- **實驗與畢業驗收項目**：
  1. 錄製至少 **30 段**「走入車後遮蔽 → 走出」及其他邊界場景影片，補齊 `H6` 評估資料集。
  2. 跑真實畫面端到端量化，通過 [04_待驗證清單.md](04_待驗證清單.md) 門檻後依序單模組畢業：
     - **幾何與盲區**（`A6/A7`、`B2/B5`）→ 畢業至 `src/geometry/`（`ipm.py`、`footprint.py`、`shadow.py`）
     - **追蹤與隱性行人**（`A5`、`C1/C3/C4/C5/C7`）→ 畢業至 `src/core/`（`tracker.py`、`latent.py`）
     - **三級風險引擎**（`D4/D6/D8`、`F1/F5/F6/F7/F8`）→ 畢業至 `src/risk/state_machine.py`

---

### M4｜`v0.5-android-real` — Stage 3：Android 手機鏡頭連線與台灣街景實測
- **先在室內跑通串流（`G5`）**：
  - 使用 Android 14+ 原生 USB UVC 網路攝影機或 `adb forward` RTSP/MJPEG，以 `AndroidPhoneSource` 實測解碼＋前處理 `< 5ms / 幀`（並可選擇透過 UDP JSON 同步收 GPS 車速與 IMU 俯仰角）。
  - **手機光學鐵律**：務必關閉 EIS 電子防手震、鎖定主鏡頭（1x）＋無限遠對焦、固定 CFR 30 FPS，否則相機內參每幀都會飄移。
- **實車與校準驗收**：
  1. **相機校準（`A1`、`A6`）**：固定車架拍攝棋盤格求出手機真實 `(K, h, θ)`（30m 內重投影誤差 `< 5%`），並做地面 `10 / 20 / 30m` 標記實測。
  2. **台灣街景評估（`E6`）**：實拍至少 5 支台灣巷弄與路邊違停影片，確認 ST-GCN 意圖準確率掉點 `< 10` 個百分點（若超標則回 `poc_01_stgcn` 微調）。
  3. 通過 `E1`、`E2`（公尺化混合軌跡 `ADE <= 0.5m`）、`E6` 後，將感知與預測模組正式畢業至 `src/core/detector.py` 與 `src/models/`。

---

### M5｜`v1.0-demo` — 全系統多執行緒整合與展示交付
- **完成目標**：
  - 實作 [02_每幀處理流程.md](02_每幀處理流程.md#4-執行緒切分架構g4-目標) 規劃的 **4 執行緒非同步管線**（`TH1 Capture` → `TH2 GPU` → `TH3 Geometry/Risk` → `TH4 Render/Encode`，搭配 `queue(maxlen=2)` 防延遲堆積），完成 `G3 / G4` 效能剖析。
  - 將渲染器淬鍊為正式 `src/viz/hud.py` 與主入口 `src/pipeline.py`。
  - 產出完整專題 Demo 影片、`state_log.csv` 分析報表與誤報率總結。

---

## 四、六大模組畢業追蹤表（`pocs/` → `src/`）

| 模組 | 內容 | 目前沙盒位置 | 模擬器驗證（Stage 1） | 畢業還缺什麼（見 `04_待驗證清單.md`） | 正式目標路徑 |
|---|---|---|---|---|---|
| **1 感知** | YOLO11n-pose + YOLO11n + 品質閘 | `pocs/poc_01_stgcn/` | ⬜（模擬器使用真值框） | 封裝 `detector`、修快取與引擎蓋左界、`118px` 閘（`E3`） | `src/core/detector.py` |
| **2 追蹤** | ByteTrack + `75` 幀保留 + 運動學 + 障礙物追蹤 | `pocs/poc_04_latent/obstacle_tracker.py` | ✅ 已測通 | CARLA/實測 `ID switch < 10%`（`C3`） | `src/core/tracker.py` |
| **3 測距** | 接地點 IPM + 尺寸先驗防呆 + 2.5D Footprint | `pocs/poc_02_geometry/` | ✅ 已測通（`A2~A7`） | 實體棋盤格 `A1` + CARLA/實測 `A6/A7` | `src/geometry/ipm.py`、`src/geometry/footprint.py` |
| **4A 遮蔽** | 盲區射線、轉角 `C`、隱性行人 `L`、出口預估 | `pocs/poc_03_shadow/`、`pocs/poc_04_latent/` | ✅ 已測通（`B2/B5`, `C1~C7`） | CARLA 30+ 段 `H6` 端到端誤差達標 | `src/geometry/shadow.py`、`src/core/latent.py` |
| **4B 意圖軌跡** | ST-GCN 過街機率 `p_cross` + 16 幀軌跡 | `pocs/poc_01_stgcn/models/` | ⬜（模型本身驗證 `~90%`） | `E1` 門檻拍板、`E2` 公尺化 `ADE`、`E6` 台灣街景 | `src/models/stgcn.py`、`src/models/head.py` |
| **5 & 6 風險與介面** | T1/T2/T3 三級狀態機、速度區間閘、HUD/BEV | `pocs/poc_05_risk/`、`pocs/poc_00_sim3d/` | ✅ 已測通（`D4/D6`, `F2/F5~F8`） | 真實感知串接後之 `F1/F4` 與 `D5/D8` 實測；多執行緒 `G4` | `src/risk/state_machine.py`、`src/viz/hud.py` |

---

## 五、刻意延後的延伸項目（不影響主線畢業）

以下項目已明確歸類為**加分項或系統邊界限制**，不在 `v1.0-demo` 主線阻塞條件內：

| 項目 | 處理原則 |
|---|---|
| **B4** 台灣在地障礙物（變電箱、盲角牆面）微調 | 需額外標註 `>= 150` 張影像，視時程裕度當作加分延伸 |
| **D9** 煞停可行性閘 `TTC_brake` | 需另定輪胎摩擦係數與最大減速度 `a_max`，排於主線完成後延伸 |
| **E5** 多人／群體 Social Pooling | 目前採單人獨立推論保低延遲，於報告中揭露為架構邊界 |
| **G1** Jetson 實體邊緣機部署 | 若無實機，以桌機 RTX 2070 實測數據搭配 TensorRT FP16 換算揭露 |
| **多層遮蔽**（障礙物遮住另一個障礙物） | 目前取第一交點，多障礙物連集列為後續版本擴充 |
| **彎道曲率走廊修正**（Yaw-rate / 方向盤轉角） | 目前假設直線／微彎行駛走廊（橫向 ±1.2m 內），於報告明確揭露適用範圍 |
