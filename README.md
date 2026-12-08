# 行人意外風險預測系統（Pedestrian Risk System）

單目攝影機的即時行人碰撞與「鬼探頭」風險預警系統主倉庫。
本倉庫採用**單一倉庫（Monorepo）內的「正式核心區 (`src/`) vs. 驗證沙盒區 (`pocs/`)」分層架構**：各階段模組先在 `pocs/poc_0x_*` 內獨立實驗與量測指標，通過 [04_待驗證清單](docs/04_待驗證清單.md) 門檻後，再畢業合入 `src/`。

---

## 專案目錄結構

```text
pedestrian_risk_system/
├── docs/                            # 全域工程規格文件（依 01~05 順序閱讀）
│   ├── 01_系統架構與模組規格.md      # 六大模組介面契約、FrameContext、P/L/O 定義與完成度
│   ├── 02_每幀處理流程.md            # 步驟 1~13 管線、頻率分層、時間預算、4 執行緒架構
│   ├── 03_風險狀態機與幾何演算法.md  # T1/T2/T3 規則、隱性行人出口預估、T3 速度區間閘
│   ├── 04_待驗證清單.md              # A~H 假設驗證方法與畢業門檻
│   ├── 05_ROADMAP.md                # 里程碑順序與畢業條件
│   └── _history/                    # 設計演進紀錄與企劃書修訂對照（v1, v2 備份）
│
├── configs/                         # 風險引擎與模擬相機預設參數（risk.yaml, camera_sim.yaml）
├── src/                             # 🏆【已畢業的正式模組區】（通過驗證門檻才移入）
│   └── README.md                    # 正式模組結構與畢業規範
│
├── pocs/                            # 🧪【各階段驗證沙盒區】（實驗腳本、評估報表、截圖）
│   ├── README.md                    # 驗證沙盒索引與規範
│   ├── common/                      # 共用資料契約與 FrameSource（Sim3D / Video / Android）
│   ├── poc_00_sim3d/                # Stage 1：純 Python 3D 場景模擬器與 7 大自動化驗證劇本
│   ├── poc_01_stgcn/                # 模組 1/2/4B 驗證：YOLO-pose + ByteTrack + ST-GCN
│   ├── poc_02_geometry/             # 模組 3 驗證：PinholeIPM、尺寸先驗防呆與 2.5D Footprint
│   ├── poc_03_shadow/               # 模組 4A-1 驗證：30m 盲區射線、轉角點 C 與 T3 區間速度閘
│   ├── poc_04_latent/               # 模組 2 升級＋4A-2：ObstacleTracker、75 幀記憶與隱性行人 L
│   └── poc_05_risk/                 # 模組 5 驗證：T1/T2/T3 三級狀態機、遲滯防抖與退化模式
│
├── tests/                           # 確定性單元測試與端到端模擬器驗證（unittest 23 項）
│
├── weights/                         # 全專案共用權重（yolo11n-pose.pt, yolo11n.pt, jaad_best.pth）
├── data/                            # 全專案共用資料集（jaad/, jaad_poses/, sample_videos/，不進版控）
├── requirements.txt                 # Python 依賴清單
└── setup_env.ps1                    # Windows CUDA 環境自動檢測與煙霧測試腳本
```

---

## `src/`（正式區）與 `pocs/`（驗證區）的關係

| 區域 | 定位 | 內容 | 規則 |
|---|---|---|---|
| `pocs/poc_0x_*` | **實驗與驗證端** | 訓練與探針腳本、評估報表、截圖、候選實作 | 可自由實驗；每個驗證沙盒對應 [05_ROADMAP.md](docs/05_ROADMAP.md) 的一個階段 |
| `src/` | **正式推論與交付端** | 通過畢業門檻的乾淨模組 | 只收已驗證代碼，不放實驗腳本或暫存產物 |
| `data/`、`weights/` | **全專案共用資產** | 影片、骨架 npz、YOLO 與 ST-GCN 權重 | 集中於根目錄，`pocs/` 與 `src/` 皆從此處讀取，不重複複製 |

---

## 模組狀態

| 模組 | 內容 | 狀態 | 目前位置 |
|---|---|---|---|
| 1 感知 | YOLO11n-pose 行人偵測＋骨架、車輛偵測 | 驗證中 (~70%，待抽出獨立 `detector` 並修快取／尺寸閘) | `pocs/poc_01_stgcn/` |
| 2 追蹤 | ByteTrack 式匹配＋`75` 幀保留＋運動學＋障礙物追蹤 | 驗證中（Stage 1 模擬通過，待實拍 `C3`） | `pocs/poc_04_latent/obstacle_tracker.py` |
| 3 測距 | 接地點 IPM＋尺寸先驗防呆＋2.5D footprint 多邊形 | 驗證中（Stage 1 模擬通過 `A2~A7`，待實體校準 `A1`） | `pocs/poc_02_geometry/` |
| 4A 遮蔽 | 隱性行人 `L`、30m 盲區射線、T3 區間速度閘 | 驗證中（Stage 1 模擬通過 `B2/B5, C1~C7`，待 `H6` 實測） | `pocs/poc_03_shadow/`、`pocs/poc_04_latent/` |
| 4B 意圖軌跡 | ST-GCN 意圖＋16 幀軌跡 | 驗證中 (~90%，待 `E1/E2/E6` 後畢業) | `pocs/poc_01_stgcn/models/` |
| 5 & 6 風險與 HUD | T1/T2/T3 三級狀態機＋雙視窗 HUD/BEV | 驗證中（Stage 1 模擬通過 `D4/D6, F2/F5~F8`） | `pocs/poc_05_risk/`、`pocs/poc_00_sim3d/` |

狀態定義：**已畢業**＝程式碼在 `src/` 且有實測數字；**驗證中**＝在 `pocs/` 有實作與數字；**設計完成**＝只有 `docs/` 文件，尚未寫程式。

---

## 畢業規則

1. 在對應的 `pocs/poc_0x_*` 沙盒內有實測數字，且通過 [04_待驗證清單](docs/04_待驗證清單.md) 對應的門檻。
2. 淬鍊後的乾淨模組移入 `src/`，以單一模組為單位 commit，message 格式 `畢業：<模組名>`。
3. 一次只畢業一個模組。不要等三個做完才整批搬——整批整合失敗時無法定位是哪一塊壞的。
4. 畢業時同步更新本 README 的模組狀態表與 [05_ROADMAP.md](docs/05_ROADMAP.md) 的里程碑。

---

## 系統核心主張（三句話）

1. 風險對象分三類：顯性行人 `P`、隱性行人 `L`、障礙物 `O`。`L` 由「`P` 走入障礙物遮蔽」轉化而來，會算出出口點與出口時間倒數。
2. 紅燈資格只給當前幀有真實觀測的對象。`L` 與純幾何假設上限黃燈，緊迫性改用聲音表達——顏色代表確認程度，聲音代表緊迫程度。
3. 假設突圍必須通過速度合理性閘：反推「能撞上」的速度區間，若整段落在人類可行帶 `[0.8, 4.0] m/s` 之外（太快或太慢），視為物理不可能，不報。

---

## 已知阻擋

| 阻擋 | 影響 | 現況 |
|---|---|---|
| 相機內參未校準 | 測距、footprint、盲區、L 的出口預估、T3 全部算不出 | 無校準檔；降級幾何模式可先跑 UI |
| 車速來源未定 | `t_ego`、`TTC`、T3 的 `v_req` 全部算不出 | OBD-II / GPS / 視覺估測三選一 |

在這兩項解決之前，系統只能跑「意圖模式」：`p_cross` 驅動黃燈，上限黃，不出紅。

---

## 資料與權重位置

集中存放於專案根目錄（大型資料與基礎 `.pt` 已設定於 `.gitignore` 不進版控）：

- `data/jaad/`（5.9G，JAAD 原始影片與 XML 標註）
- `data/jaad_poses/`（116M，20+16 幀正規化骨架序列 `.npz`）
- `data/sample_videos/`（測試街景與路口短片）
- `weights/yolo11n-pose.pt`、`weights/yolo11n.pt`（YOLO11 預訓練權重）
- `weights/jaad_best.pth`（5.3M，ST-GCN 已訓練最佳權重；同份保留於 `pocs/poc_01_stgcn/checkpoints/jaad_best.pth`）
