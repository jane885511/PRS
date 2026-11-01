# 行人骨架動向與碰撞風險預測子系統 (Pedestrian Prediction)

> **這個 repo 是訓練與資料端（2026-11-01 起）。** 系統整合、設計文件與最終交付物在主倉庫 `../pedestrian_risk_system`。本 repo 的定位是「ST-GCN 若需重新訓練時用的完整環境」：模型權重、訓練腳本、JAAD 資料、評估工具。

基於單目行車紀錄器視角的行人行為意圖與未來軌跡預測系統。使用 **YOLO-pose (COCO-17)** 偵測人體骨架關節，透過 **ByteTrack / IoU 追蹤器** 保持跨幀識別，並以 **ST-GCN (Spatial-Temporal Graph Convolutional Network)** 學習骨架時空拓撲特徵，同時預測行人未來 **過街意圖 (Crossing Intent)** 與未來 16 幀的 **骨盆中心軌跡 (Future Hip Trajectory)**。

---

## 系統架構圖 (System Architecture)

```
       +---------------------------------------------+
       |   單目行車紀錄器畫面 (Dashcam Video Stream)   |
       +---------------------------------------------+
                              |
                              v
       +---------------------------------------------+
       |  YOLO11-pose (17 COCO Keypoints: x, y, conf)|
       +---------------------------------------------+
                              |
                              v
       +---------------------------------------------+
       |   Pedestrian Tracker (IoU / ByteTrack 關聯) |
       |     - 跨幀 ID 保持與平滑                     |
       |     - 滾動骨架歷史緩衝區 (T=20 幀)           |
       +---------------------------------------------+
                              |
                              | 序列張量: (N, 3, T=20, V=17, M)
                              v
+-------------------------------------------------------------+
|          ST-GCN (時空圖卷積神經網絡) 特徵抽取器                |
|                                                             |
|  [空間維度 Graph Conv]                                       |
|  - COCO-17 骨架圖拓撲 (Floyd-Warshall 最短路徑)              |
|  - 距離分區策略 (Distance Partitioning):                    |
|      * Partition 0 (k=1): 中心節點自環 (d = 0)               |
|      * Partition 1 (k=2): 1-Hop 直接鄰居 (d = 1)             |
|      * Partition 2 (k>=3): 2-Hop 及更遠節點 (d >= 2)         |
|  - 可學習邊緣權重重要性矩陣 (Learnable Edge Importance M)    |
|                                                             |
|  [時間維度 Temporal Conv]                                    |
|  - 1D 時間卷積核 Kernel Size = 9, Stride = 1 / 2            |
|  - 殘差結構 (Residual Shortcuts) + BatchNorm + Dropout       |
+-------------------------------------------------------------+
                              |
                              | 全域池化特徵 (N, 256)
                              v
+-------------------------------------------------------------+
|              多任務預測頭 (Multi-Task Heads)                |
|                                                             |
|   +-----------------------+     +------------------------+  |
|   | 意圖分類 (Intent Head)|     | 軌跡回歸 (Traj Head)   |  |
|   | 輸出 2 類 Logits:     |     | 輸出未來 T_f=16 幀     |  |
|   | Cross vs. Not Cross   |     | 歸一化 hip (x, y) 座標 |  |
|   +-----------------------+     +------------------------+  |
+-------------------------------------------------------------+
                              |
                              v
       +---------------------------------------------+
       |       碰撞風險評估與視覺化疊圖 (Visual HUD)  |
       |  - 綠色 SAFE (< 35%): 沿人行道/無穿越傾向   |
       |  - 黃色 CAUTION (35% ~ 70%): 潛在橫越可能   |
       |  - 紅色 HIGH ALERT (> 70%): 高風險橫越車道  |
       |  - 畫未來 16 幀預測軌跡航線點               |
       +---------------------------------------------+
```

---

## 專案目錄結構

```
pedestrian_prediction/
├── README.md               # 專案架構說明與執行指南
├── requirements.txt        # 依賴清單
├── configs/
│   └── default.yaml        # 模型超參數、訓練、追蹤與資料集配置
├── models/
│   ├── __init__.py
│   ├── stgcn.py            # ST-GCN 核心 (COCO-17 距離分區, STGCNBlock, 多任務前向)
│   └── head.py             # 意圖分類頭 + 未來 16 幀軌跡回歸頭 + 多任務損失
├── data/
│   ├── __init__.py
│   ├── tracker.py          # 跨幀行人追蹤器 (ByteTrack/IoU 關聯, 歷史緩衝)
│   └── pose_dataset.py     # 骨架序列 Dataset、資料增強 (水平翻轉+左右鏡像關節對調)
├── pipeline/
│   ├── __init__.py
│   ├── extract_poses.py    # 離線骨架抽取腳本 (影片 -> YOLO-pose -> .npz 序列)
│   └── demo.py             # 即時/模擬 Demo (影片或合成動態骨架 -> 疊圖渲染輸出)
├── train/
│   ├── __init__.py
│   ├── train.py            # 訓練腳本 (BCE 意圖 + lambda*MSE 軌跡, AdamW, Cosine)
│   └── eval.py             # 評估腳本 (AUC, Accuracy, Precision, Recall, ADE, FDE)
└── utils/
    ├── __init__.py
    └── visualization.py    # 17 關節骨架著色、未來軌跡漸變點繪製、警告標籤
```

---

## 安裝指南 (Installation)

### 1. 環境需求
- Python 3.10+
- PyTorch >= 2.1.0 (支援 CPU 或 CUDA)

### 2. 安裝依賴
在 `pedestrian_prediction` 目錄下執行：
```bash
pip install -r requirements.txt
```

---

## 快速驗證 (Smoke Test)

在 `pedestrian_prediction` 目錄下執行前向推論煙霧測試：
```bash
python -c "import torch, sys; sys.path.insert(0, '.'); from models.stgcn import STGCN; m = STGCN(); x = torch.randn(2,3,20,17,2); out = m(x); print('FORWARD OK', out.shape)"
```
當終端顯示 `FORWARD OK torch.Size([2, 34])` 即表示骨架圖建置、距離分區、時空卷積及雙任務頭前向完全正常。

---

## 資料準備 (Data Preparation)

### 方式 A: 離線骨架抽取 (從行車影片)
使用 `extract_poses.py` 批次從影片中透過 YOLO-pose 抽取骨架滑動視窗（觀測長度 $T=20$，預測長度 $T_f=16$）：
```bash
python pipeline/extract_poses.py --video path/to/dashcam.mp4 --output data/train_poses.npz --conf 0.35
```

### 方式 B: 使用內建合成骨架資料 (快速開發驗證)
若尚未標註或無現成影片，系統內建動態人體動力學骨架產生器：
```bash
python pipeline/extract_poses.py --synthetic --num-samples 200 --output data/train_poses.npz
```

---

## 模型訓練 (Training)

執行訓練腳本，採用 AdamW 優化器與 Cosine 退火排程，結合多任務損失：
$$\mathcal{L} = \mathcal{L}_{\text{BCE}}(\text{intent}) + \lambda_{\text{traj}} \cdot \mathcal{L}_{\text{MSE}}(\text{traj})$$

```bash
# 使用預設設定檔訓練 40 個 Epoch
python train/train.py --config configs/default.yaml --epochs 40 --batch-size 32 --lr 0.001

# 指定特定權重保存目錄與損失加權
python train/train.py --epochs 30 --lambda-traj 1.5 --save-dir ./checkpoints
```
訓練完成後將自動儲存 `best_model.pth`、`last_model.pth` 及訓練曲線圖 `training_curves.png`。

---

## 模型評估 (Evaluation)

執行 `train/eval.py` 評估意圖分類指標 (ROC-AUC, Accuracy, F1) 與未來軌跡位移誤差 (ADE, FDE)：
```bash
python train/eval.py --checkpoint checkpoints/best_model.pth --data-path data/val_poses.npz
```

輸出範例：
```
=======================================================
       PEDESTRIAN PREDICTION EVALUATION REPORT       
=======================================================
 [Intent Classification]
  * ROC-AUC:          0.9412
  * Accuracy:         89.50%
  * Precision:        0.8846
  * Recall:           0.9200
  * F1-Score:         0.9020
-------------------------------------------------------
 [Trajectory Forecasting (Normalized)]
  * ADE (Avg Error):  0.0315
  * FDE (Final Error):0.0520
  * de_step_4         : 0.0182
  * de_step_8         : 0.0294
  * de_step_12        : 0.0410
  * de_step_16        : 0.0520
=======================================================
```

---

## 即時 Demo (Real-time Demo)

### 1. 動態合成行人骨架模擬 Demo (免輸入影片即跑)
即使沒有攝影機或影片檔，Demo 亦能完整展示追蹤、ST-GCN 推論與軌跡疊圖：
```bash
python pipeline/demo.py --synthetic --frames 60 --output output_demo.mp4
```

### 2. 真實行車記錄器影片推論 Demo
使用 YOLO11-pose 進行即時骨架偵測，結合 ST-GCN 進行風險預警：
```bash
python pipeline/demo.py --video path/to/dashcam.mp4 --checkpoint checkpoints/best_model.pth --output result.mp4
```

### 3. 即時 WebCam 鏡頭 Demo
```bash
python pipeline/demo.py --video 0 --conf 0.4 --show
```


---

## 環境建置 (venv)

專案使用專案內虛擬環境 `venv/`（Python 3.9 + torch 2.6.0+cu124 + ultralytics 8.4）。

新機器重建:
```powershell
.\setup_env.ps1        # 一鍵: 建 venv + 装 torch cu124 + 其餘依賴
.\venv\Scripts\Activate.ps1
```

啟用後執行:
```powershell
python pipeline\demo.py --source data\sample_videos\yongedundas_scramble.webm
```

注意: torch CUDA 版請固定用 `--index-url https://download.pytorch.org/whl/cu124`（requirements.txt 裡的 torch 條目預設會抓 CPU 版）。
