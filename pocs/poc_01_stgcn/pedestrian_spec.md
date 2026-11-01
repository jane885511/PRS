# 專題實作規格: 基於純視覺的行人碰撞預測警告 (行人骨架動向預測子系統)

## 目標
行車紀錄器單鏡頭視角, 針對畫面中的「行人」做未來動向預測:
- YOLO-pose (nano) 逐幀偵測行人 + 17 個 COCO 關鍵點
- 時間窗的骨架序列 (T 幀 x 17 關節 x 2D 座標 + 信心值)
- ST-GCN 學習骨架時空特徵, 預測行人未來軌跡/過街意圖
- 純行人 focus (本子系統不做車輛/障礙物交互, 後續擴充)

## 技術堆疊
- Python 3.10+, PyTorch (CUDA), ultralytics (YOLO11n-pose.pt 或 yolo26n-pose)
- ST-GCN 自實作 (參考原論文骨架: 空間圖卷積 + 時間卷積, 分區策略 partition A/B/C)
- 可選: Depth Anything V2 Small (單目深度, 未來測距擴充預留)

## 交付結構 (在當前工作目錄建立)
pedestrian_prediction/
  README.md          # 架構說明+執行方式
  requirements.txt   # 依賴
  configs/default.yaml
  models/stgcn.py        # ST-GCN 完整實作 (Graph 17關節鄰接矩陣+距離矩陣, STGCNBlock, 前向)
  models/head.py         # 預測頭: 意圖分類 (cross/not) + 未來 T_f 幀骨幹點 (hip 軌跡) 回歸
  data/pose_dataset.py   # Dataset: 影片/幀序列 → YOLO-pose → 骨架序列張量; 資料增強
  data/tracker.py        # 簡易 IoU/ByteTrack 行人追蹤 (跨幀 ID 保持)
  pipeline/demo.py       # 即時 demo: 影片輸入 → 偵測+追蹤+預測 → 疊圖輸出 (畫未來軌跡+風險色)
  pipeline/extract_poses.py  # 離線骨架萃取: 影片 → .npy 骨架序列
  train/train.py         # 訓練腳本 (JAAD/PIE 或自標資料, BCE 意圖 + MSE 軌跡, AdamW, cosine)
  train/eval.py          # 評估: AUC (意圖) / ADE·FDE (軌跡)
  utils/visualization.py # 骨架/軌跡疊圖

## ST-GCN 實作要點
- 17 關節 COCO 順序, 鄰接矩陣: 骨架邊 + 自環; 距離分區 k=1 (中心) / k=2 (近鄰) / k>=3 (遠)
- 時間維: 1D 卷積 kernel=9, 序列長 T=20 幀觀察窗
- 輸出: 意圖 logits (2類) + hip 未來 16 幀 (x,y) 歸一化座標
- 損失: BCE + lambda * MSE

## 品質要求
- 所有 .py 可 import 不報錯; demo.py 用合成骨架資料可跑通 forward
- requirements.txt 固定版本
- README 含: 架構圖 (ASCII), 安裝, 資料準備, 訓練, demo 指令
