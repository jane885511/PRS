# 驗證沙盒區（PoC Sandboxes）

本目錄存放各階段模組在「正式畢業進入 `src/` 之前」的實驗腳本、訓練程式、評估報表與視覺化產物。
所有沙盒共用根目錄的 `../../data/`（資料集與測試影片）與 `../../weights/`（模型權重）。

## 沙盒規劃（對齊 `docs/05_ROADMAP.md`）

| 沙盒目錄 | 對應里程碑 | 驗證項目（詳見 `docs/04_待驗證清單.md`） | 狀態 |
|---|---|---|---|
| `poc_00_sim3d/` | Stage 1 模擬器 | 輕量純 Python 3D 場景、HUD/BEV、7 劇本自動化驗證與 Android/Video `FrameSource` | 已建立（純 Python 3D 模擬器） |
| `poc_00_city_drive/` | Stage 1 互動城市 | 可自由操駕 3D 多街區城市、建築碰撞、多行人與 NPC 車輛即時測試同一風險管線 | 已建立（純 Python 可駕駛城市） |
| `poc_01_stgcn/` | `v0.1` / `v0.6-perception` | ST-GCN 意圖與 16 幀軌跡訓練、像素錨定驗證、ByteTrack 基礎追蹤 | 已建立（`v0.1-stgcn-validated`） |
| `poc_02_geometry/` | `v0.2-geometry` | A1 內參校準、A2~A7 IPM 測距精度、尺寸先驗防呆與 2.5D footprint IoU | 實作完成，通過單元測試與模擬驗證 |
| `poc_03_shadow/` | `v0.3-shadow` | B2 盲區陰影多邊形、B5 轉角點 C 選取、T3 區間速度閘（D4/D6） | 實作完成，通過單元測試與模擬驗證 |
| `poc_04_latent/` | `v0.4-latent` | A5 障礙物相對錨定、C1~C7 隱性行人 L 與增強版 Tracker（75 幀記憶） | 實作完成，通過單元測試與模擬驗證 |
| `poc_05_risk/` | `v0.5-risk` | F1~F8 三級狀態機、遲滯防抖、意圖／降級幾何退化模式與 CSV 日誌 | 實作完成，通過單元測試與模擬驗證 |
