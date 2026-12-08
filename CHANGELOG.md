# 更新日誌（CHANGELOG）

本文件彙整「行人意外風險預測系統（Pedestrian Risk System）」自 **2026-10-12** 初始子系統建立至 **2026-11-28** 之間的完整演進歷程，資料來源涵蓋 Git 提交紀錄、`docs/_history/` 修訂對照、各階段驗證報表與測試腳本。

---

## 里程碑總覽

| 階段 | 代號 | 日期 | 核心成果 | 狀態 |
|---|---|---|---|---|
| **Phase 0** | `poc_pedestrian_stgcn` | 2026-10-12 ～ 10-14 | YOLO11-pose + ByteTrack + ST-GCN 雙頭模型與 JAAD 訓練驗證 | ✅ 已完成（納管為 `pocs/poc_01_stgcn/`） |
| **設計演進** | 狀態機 v1 → v2 → v3 | 2026-10-27 ～ 11-01 | 由 5 類代號收斂為 `P / L / O` 三類實體與 `T1 / T2 / T3` 風險階梯 | ✅ 已定案 |
| **M0** | `v0.1-docs` | 2026-11-01 | 成立主倉庫、整併 `src/` 與 `pocs/` 單一倉庫架構、完成 `docs/01~05` 工程規格 | ✅ 已完成 |
| **M1** | `v0.2-sim3d` | 2026-11-23 ～ 11-25 | 完成模組 2/3/4A/5/6 與雙模擬器（7 劇本 + 可操駕 3D 城市），23 項測試全 PASS | ✅ 已完成 |
| **M2** | `v0.3-perception-bridge` | 2026-11-28 ～ | ROI vs. CUDA Graph 實證基準、模組 1 `PerceptionDetector` 封裝與 `SimRiskPipeline` 橋接 | 🚧 進行中 |
| **M3** | `v0.4-carla-eval` | — | CARLA 離線擬真影片（30+ 段）端到端驗收與幾何／追蹤／風險模組畢業進 `src/` | ⬜ 待開始 |
| **M4** | `v0.5-android-real` | — | Android 手機鏡頭連線、棋盤格內參校準（`A1`）與台灣街景實測（`E6`） | ⬜ 待開始 |
| **M5** | `v1.0-demo` | — | 4 執行緒（`TH1–TH4`）即時管線整合、`src/pipeline.py` 與結案 Demo | ⬜ 待開始 |

---

## 詳細開發歷程（依時間倒序）

### 2026-11-28｜`M2 (v0.3-perception-bridge)` 感知推論加速實證與模組 1 封裝

- **ROI 裁切 vs. CUDA Graph 加速實測（RTX 2070, 6 支 1080p 影片, 357 幀, 919 基準行人）**：
  - 新增 [bench_roi_modes.py](pocs/poc_01_stgcn/train/bench_roi_modes.py)（報告：[bench_roi_modes.json](pocs/poc_01_stgcn/output/bench_roi_modes.json)）：驗證「裁掉中央 40%、僅留左右兩邊」對 `YOLO11n-pose` 的實際效益——雖然輸入像素減少約 40%（`0.94 MP → 0.56 MP`），但端到端僅提速 **1.08x**（`13.92 ms → 12.90 ms`，`side_batch2` 更僅 **1.01x**），且因街景與 JAAD 行車視角下各有 **47.8% / 47.3%** 行人位於畫面中央 40%，整體召回率直接掉至 **51.6%**，並產生 **28 次**跨接縫框。
  - 新增 [bench_hband_and_cudagraph.py](pocs/poc_01_stgcn/train/bench_hband_and_cudagraph.py)（報告：[bench_hband_and_cudagraph.json](pocs/poc_01_stgcn/output/bench_hband_and_cudagraph.json)）：實測 4 組水平帶狀裁切 `hband`（`[0.15, 0.85]` ～ `[0.25, 0.85]`）與零額外依賴的 **PyTorch FP16 + GPU Resize/NMS + `torch.cuda.CUDAGraph`**。結果顯示：
    - 不裁圖的 **`cudagraph_fp16_full`**（`1×3×736×1280`）端到端延遲由 `14.13 ms` 降至 **`8.09 ms`**（p95 `9.44 ms`、純 Forward `5.28 ms`、**1.75x 加速**），全影片召回率達 **99.8%**（JAAD 達 **100.0%**），骨架平均誤差僅 **0.34 px**。
    - 疊加水平帶狀裁切 `hband [0.15, 0.85]` 雖可再降至 `7.02 ms`（`2.01x`），但會付出約 3–5% 召回率損失與邊緣骨架偏移，因此正式預設採用全圖 `cudagraph_fp16`。
  - 同步確認本機 Python 3.9 CUDA 環境尚未安裝 `onnx`、`onnxslim` 與 `tensorrt`（`onnxruntime 1.19.2` 僅含 CPU provider），後續若有需要再行安裝匯出 TensorRT FP16 engine。
- **模組 1 封裝與 `SimRiskPipeline` 橋接**：
  - 新增 [detector.py](pocs/poc_01_stgcn/pipeline/detector.py)（`PerceptionDetector` / `DetectorConfig`）：
    - 整合 `YOLO11n-pose`（支援 `cudagraph_fp16`、`direct_fp16`、`ultralytics` 後端，CPU 環境自動退回 `ultralytics`）與 `YOLO11n` 15 Hz 半頻車輛／障礙物偵測。
    - 實作並修補 `docs/02_每幀處理流程.md` 步驟 3b 與 4 規範：非推論幀沿用上一幀快取並標記 `stale=True`（消除奇數幀閃爍）、修正 `demo_dual.py` 自車引擎蓋左界誤寫為 `0.25*H` 之筆誤為 `0.25*W`、幽靈骨架品質閘（`vis >= 0.30`、`spread_x > 5`、`spread_y > 5`）、單次正規化 `kps_norm`，以及 `bbox_h >= 118px` 身高尺寸閘（`is_reliable_size`）。
  - 更新 [pipeline/__init__.py](pocs/poc_01_stgcn/pipeline/__init__.py) 為延遲載入，避免無 `torch`/`tqdm` 環境從倉庫根目錄匯入 `detector` 時受舊腳本頂層匯入牽連。
  - 更新 [pipeline_sim.py](pocs/poc_00_sim3d/pipeline_sim.py) 與 [run_sim.py](pocs/poc_00_sim3d/run_sim.py)：`SimRiskPipeline` 支援選配注入 `detector`，`run_sim.py` 新增 `--use-detector` 與 `--pose-backend` 參數以直接驅動 `RecordedVideoSource` / `AndroidPhoneSource`。
  - 新增單元與管線整合測試 [test_detector.py](tests/test_detector.py)。

---

### 2026-11-25｜SIL 互動啟動器與城市自動駕駛全狀態截圖驗證

- 新增一鍵啟動腳本 [run_simulator.ps1](run_simulator.ps1) 與 [run_simulator.bat](run_simulator.bat)，自動探測 `.env_detected.json` / `venv` / 系統 Python 並提供 6 種模式選單（`city`、`city-auto`、`sim3d`、`headless-sim3d`、`headless-city`、`test`）。
- 執行 `poc_00_city_drive` 無頭自動駕駛 110 步全狀態驗證（產出 `pocs/poc_00_city_drive/output/screenshots/city_f000..f100_*.png`），完整覆蓋 `T1 CRUISE`、`T1 TRACK_WATCH`、`T3 CAUTION_BLIND`、`T1 CAUTION_TRACK` 與 `T1 ALERT`。
- 納管 `data/sample_videos/2026-11-25 20-57-36.mkv` 測試影像。

---

### 2026-11-23｜`M1 (v0.2-sim3d)` Stage 1 下游核心全模組與雙 3D 模擬器閉環

在尚未取得實體相機內參與 CARLA 錄製影片前，完成原本 0% 的模組 3、4A、5 與模組 2 升級實作，並建立統一資料契約與兩套純 Python 3D 模擬測試床：

- **共用契約與輸入抽象（`pocs/common/` + `configs/`）**：
  - 建立 [contracts.py](pocs/common/contracts.py)（`CameraCalibration`、`PedDetection`、`ObjDetection`、`PedestrianTrackState`、`ObstacleTrack`、`LatentPedestrian`、`ShadowPolygon`、`RiskSummary`、`WorldState`、`FrameContext`）。
  - 建立 [frame_source.py](pocs/common/frame_source.py)，抽象統一 `FrameSource` 介面並預先實作 Stage 2 `RecordedVideoSource` 與 Stage 3 `AndroidPhoneSource`（USB UVC / RTSP / MJPEG + UDP JSON 車速／IMU 遙測）。
  - 建立預設參數檔 [risk.yaml](configs/risk.yaml) 與 [camera_sim.yaml](configs/camera_sim.yaml)。
- **核心演算法沙盒實作（`pocs/poc_02` ～ `poc_05`）**：
  - **模組 3 幾何測距（`pocs/poc_02_geometry/`）**：實作 `PinholeIPM`（地面單應性投影＋邊界裁切保護＋`Y_prior` 尺寸先驗交叉校驗防呆，差異 `> 20%` 取較近距離）與 2.5D 障礙物地面 `footprint_bev` 多邊形生成及凸多邊形 IoU。
  - **模組 4A-1 盲區與 T3（`pocs/poc_03_shadow/`）**：實作 30m 盲區射線投射、臨車道轉角點 `C` 選取、T3 雙向速度合理性區間閘（`[v_low, v_high] ∩ [0.8, 4.0] m/s`）與無內參 2D 降級扇區。
  - **模組 2 升級＋4A-2 隱性行人 `L`（`pocs/poc_04_latent/`）**：實作 `ObstacleTracker`（IoU 關聯 + 15 幀靜/動判定）與 `EnhancedPedestrianTracker`（75 幀記憶、遮蔽前清潔速度隔離、EMA `vel_std`），以及 `LatentPedestrianManager`（3 重遮蔽條件、`ΔL0` 相對障礙物錨定、出口點 `E` 與 `[t_exit_min, t_exit_max]` 計算、`v · n_road <= 0` `DORMANT` 方向閘）。
  - **模組 5 風險狀態機（`pocs/poc_05_risk/`）**：實作 T1/T2/T3 三級狀態機與嚴格優先序聚合、非對稱遲滯防抖（`enter=2 / exit=5` + `1.0s` 冷卻）、無車速意圖模式（F6）、無內參降級模式（F7）與 `StateLogWriter` CSV 日誌。
- **Stage 1 雙模擬器與自動化測試**：
  - **7 劇本驗證模擬器（`pocs/poc_00_sim3d/`）**：建置 `SimRiskPipeline`、雙視窗 HUD + BEV + 底部 `WorldState` 面板（支援無頭 OpenCV 下自動切換 Tkinter + Pillow GUI），跑通全部 7 大自動化劇本（[sim_report.json](pocs/poc_00_sim3d/output/sim_report.json) 全 PASS，包含鬼探頭出口點 `E` 中位誤差 `0.25m`、`t_exit` 誤差 `0.01s`、`0` 次 ID switch、提前預警 `1.93s`）。
  - **可操駕 3D 模擬城市（`pocs/poc_00_city_drive/`）**：建置 `3×3` 棋盤格街區、16 棟帶立面大樓碰撞、NPC 車輛、14 名自主行人與快捷鍵即時生成鬼探頭測試（`G` 鍵）。
  - **確定性測試集（`tests/`）**：建立 `test_geometry_ipm.py`、`test_shadow_and_t3.py`、`test_latent_pedestrian.py`、`test_risk_state_machine.py`、`test_sim3d_end_to_end.py`、`test_city_drive.py`，全套 **23 / 23 項** 單元與端到端測試通過。

---

### 2026-11-01｜`M0 (v0.1-docs)` 風險狀態機演進、主倉庫成立與單一倉庫整併

此日完成從獨立實驗原型到主倉庫工程化規格的重大轉折（對應 Git commits `a12116a`、`4667d81`、`a66e38a`、`a9867f1`）：

1. **ST-GCN 驗證快照定版（`a12116a`）**：
   - 於 JAAD 骨架序列（218 個 `.npz`，20 幀觀測 + 16 幀未來、含 `pad-dropout` 增廣）完成訓練與評估，取得 Test AUC `0.840` / Val AUC `0.887`（checkpoint 評分準則 `val_auc - 2*ADE`）。
   - 產出 `風險狀態機 v3`、`每幀處理流程 v2`、`待驗證清單 v2` 移交主倉庫。
2. **主倉庫成立與架構重構（`4667d81` → `a66e38a`）**：
   - 確立 **Monorepo 分層架構**：`src/`（僅收已通過驗證門檻之正式模組，一次只畢業一個模組）vs. `pocs/`（驗證沙盒區）vs. 共用根目錄 `weights/` 與 `data/`。
   - 重構規格書體系為 [01_系統架構與模組規格.md](docs/01_系統架構與模組規格.md) ～ [05_ROADMAP.md](docs/05_ROADMAP.md)，並將歷史演進備份於 [docs/_history/](docs/_history/)。
   - **狀態機 v2 → v3 核心決策定案**（詳見 [演進與企劃書修訂對照.md](docs/_history/演進與企劃書修訂對照.md)）：
     - 將 v2 的 5 類對象（`R1 / R2a / R2b / R3s / R3d`）收斂為 3 類實體 **`P`（顯性行人）／`L`（隱性行人）／`O`（障礙物）**。
     - 確立 **紅燈資格鐵律**：僅當前幀有真實觀測之 `P` 與 `O` 本體可進紅燈 `ALERT`；`L`（T2）與純幾何假設 `O.hypo`（T3）上限黃燈，改以閃爍邊框、倒數與語音強度區分緊迫度。
     - **T3 改採「雙向速度合理性區間閘」**：解決舊版單點速度在 `d_lateral < 0.5m` 貼車道障礙物下算出極低速而被誤濾的系統性漏報。
     - **新增步驟 6.3 隱性行人出口預估**：計算射線與 `∂O` 交點 `E` 及出口／走廊時間區間。
3. **雙層混合 TTC、相對錨定與雙軌 ROADMAP 補齊（`a9867f1`）**：
   - 明確分工 ST-GCN（近未來 `0–0.53s` 意圖 `p_cross` 與起步軌跡）與 BEV 運動學線性外推（中遠期 `0.53–6.0s` 走廊交會 `TTC`）。
   - 為隱性行人 `L` 導入障礙物相對座標錨定 `ΔL0 = L0 - O_ref(t0)`，抵消自車前進與俯仰誤差。
   - 確立 Stage 1（Sim3D）→ Stage 2（CARLA 離線）→ Stage 3（Android 實拍）三階段統一 `FrameSource` 推進策略。

---

### 2026-10-27｜風險狀態機 v1 初版規格

- 撰寫初版 [風險狀態機_v1_20261027.md.bak](docs/_history/風險狀態機_v1_20261027.md.bak)，確立 6 態（`CRUISE`、`TRACK_WATCH`、`CAUTION_TRACK`、`CAUTION_BLIND`、`ALERT`、`DEGRADED`）與「升階立即、降階延遲」不對稱遲滯原則。
- 後續盤點出 3 項結構限制（靜態障礙物無 `p_cross` 無法升紅、無車速時無觸發路徑、Phantom 紅燈與盲區純假設語意衝突），成為 11/01 推進至 v2 與 v3 的起點。

---

### 2026-10-12 ～ 2026-10-14｜Phase 0：`poc_pedestrian_stgcn` 初始原型開發與實測

從 [pedestrian_spec.md](pocs/poc_01_stgcn/pedestrian_spec.md) 啟動專案首個實作原型（現位於 `pocs/poc_01_stgcn/`）：

- **10/12**：建立 ST-GCN 核心架構（`models/stgcn.py`：COCO-17 骨架距離三分區圖卷積 + 時間卷積；`models/head.py`：過街意圖分類頭＋未來 16 幀 hip 軌跡回歸頭）、資料集管線（`pose_dataset.py`、`extract_poses.py`）與訓練／評估腳本（`train.py`、`eval.py`）。
- **10/13**：完成第一輪模型訓練與多輪視覺化除錯（`screenshots/` 留下多組 JAAD 與街景縮放驗證截圖），實作 `tracker.py` 跨幀追蹤與「相對位移軌跡錨定（`traj_rel = traj - traj[0] + hip`）」，解決模型絕對座標輸出漂移 150–400 px 的問題，並產出像素級驗收報告 [agy_verify_report.txt](pocs/poc_01_stgcn/docs/agy_verify_report.txt)（3 支測試片 `agy_out_0025.mp4`、`agy_out_tju_inter.mp4`、`agy_out_tju_herzen.mp4` 最大誤差分別為 `25.84 px`、`48.34 px`、`19.00 px`，全數通過 `<= 80 px` 門檻）。
- **10/14 ～ 11/01**：整合雙模型偵測流程 `demo_dual.py`（`YOLO11n-pose` 行人＋`YOLO11n` 半頻車輛偵測）、JAAD 專用資料抽取與訓練腳本（`extract_poses_jaad_v2.py`、`train_jaad.py`、`eval_test_jaad.py`）與 Windows CUDA 自動環境適配腳本 [setup_env.ps1](setup_env.ps1)。
