# 驗證沙盒區（PoC Sandboxes）

本目錄存放各階段模組在「正式畢業進入 `src/` 之前」的實驗腳本、訓練程式、評估報表與視覺化產物。
所有沙盒共用根目錄的 `../../data/`（資料集與測試影片）與 `../../weights/`（模型權重）。

## 沙盒規劃（對齊 `docs/05_ROADMAP.md`）

| 沙盒目錄 | 對應里程碑 | 驗證項目（詳見 `docs/04_待驗證清單.md`） | 狀態 |
|---|---|---|---|
| `poc_01_stgcn/` | `v0.1` / `v0.6-perception` | ST-GCN 意圖與 16 幀軌跡訓練、像素錨定驗證、ByteTrack 基礎追蹤 | 已建立（`v0.1-stgcn-validated`） |
| `poc_02_geometry/` | `v0.2-geometry` | A1 內參校準、A6 IPM 測距精度、A7 障礙物 footprint IoU | 待建立 |
| `poc_03_shadow/` | `v0.3-shadow` | B2 盲區陰影多邊形誤差、B5 車道側轉角點 C 選取 | 待建立 |
| `poc_04_latent/` | `v0.4-latent` | C1~C7 隱性行人 L 遮蔽轉化、出口點 E 與出口時間 `t_exit` 精度 | 待建立 |
| `poc_05_risk/` | `v0.5-risk` | F1~F8 三級狀態機、D4/D6 區間式速度閘回歸測試 | 待建立 |

