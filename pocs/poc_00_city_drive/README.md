# `poc_00_city_drive/` — 可操駕 3D 模擬城市與多行人驗證環境

在與 [poc_00_sim3d](../poc_00_sim3d/README.md) 相同的核心運算流水線（`SimRiskPipeline`：IPM 單應距估測、2.5D 佔位框、陰影射線、隱行人 `L` 與 `T1/T2/T3` 分級警報 + 即時 `WorldState` 列表）之上，提供一個可自由駕駛的城市環境：

- **3x3 都市棋盤格道路**：`X, Y in {-45, 0, +45}` 三縱三橫大街、9 個路口斑馬線、16 棟帶建築立面與窗帶的 3D 街區大樓（含車身 AABB 碰撞阻擋與近裁剪面 `z_c >= 0.5m` 裁剪）。
- **多車輛與多行人混合交通**：靜止路邊車輛 + 巡迴行駛的 NPC 車輛，以及 **14 名預設自主行人**（人行道巡邏、斑馬線通行、盲區車輛後方鬼探頭）。
- **互動式操控介面（Tkinter + Pillow）**：
  - `W` / `Up`：加速前進，`S` / `Down`：減速或倒車
  - `A` / `Left`、`D` / `Right`：左右轉向（`Space` 煞車）
  - `G`：在車前自動生成「盲區路邊車 + 鬼探頭行人」即時測試 T2/T3 反應
  - `L`：開關底部 `WorldState` 即時追蹤表；`M`：開關右上角城市小地圖
  - `V`：切換 `F6 NoSpeed` 降級模式；`K`：切換 `F7 NoCalib` 降級模式
  - `P`：暫停 / 繼續；`R`：重置城市；`Esc` / `Q`：離開

## 執行指令

```bash
# 啟動互動式駕駛視窗
python -m pocs.poc_00_city_drive.run_city

# 無視窗自動駕駛示範並儲存截圖
python -m pocs.poc_00_city_drive.run_city --headless --steps 110 --autopilot --spawn-ghost-at 5 --save-screenshots pocs/poc_00_city_drive/output/screenshots
```
