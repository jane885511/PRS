"""Generate a closed-loop end-to-end per-frame pipeline diagram for docs/02_每幀處理流程.md."""

from __future__ import annotations

from pathlib import Path
from typing import Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch


def _configure_fonts() -> Tuple[FontProperties, FontProperties]:
    plt.rcParams["font.family"] = "sans-serif"
    plt.rcParams["font.sans-serif"] = ["Microsoft JhengHei", "DejaVu Sans", "Segoe UI Symbol"]
    plt.rcParams["axes.unicode_minus"] = False
    return FontProperties(weight="normal"), FontProperties(weight="bold")


def _box(
    ax: plt.Axes,
    x: float,
    y: float,
    w: float,
    h: float,
    title: str,
    body: str,
    bg: str,
    edge: str,
    font_bold: FontProperties,
    font_reg: FontProperties,
    lw: float = 1.8,
    ls: str = "-",
    title_color: str = "#0F172A",
    body_color: str = "#334155",
    title_size: float = 9.8,
    body_size: float = 7.9,
    align: str = "left",
) -> None:
    patch = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.02,rounding_size=0.11",
        facecolor=bg,
        edgecolor=edge,
        linewidth=lw,
        linestyle=ls,
        zorder=3,
    )
    ax.add_patch(patch)

    tx = x + w * 0.5 if align == "center" else x + 0.16
    ha = "center" if align == "center" else "left"

    if body:
        ax.text(tx, y + h - 0.21, title, fontproperties=font_bold, fontsize=title_size, color=title_color, ha=ha, va="center", zorder=5)
        ax.text(
            tx,
            y + (h - 0.30) * 0.48,
            body,
            fontproperties=font_reg,
            fontsize=body_size,
            color=body_color,
            ha=ha,
            va="center",
            linespacing=1.34,
            zorder=5,
        )
    else:
        ax.text(tx, y + h * 0.5, title, fontproperties=font_bold, fontsize=title_size, color=title_color, ha=ha, va="center", zorder=5)


def _arrow(
    ax: plt.Axes,
    p1: Tuple[float, float],
    p2: Tuple[float, float],
    color: str = "#334155",
    lw: float = 1.8,
    ls: str = "-",
    rad: float = 0.0,
    zorder: int = 4,
) -> None:
    arr = FancyArrowPatch(
        p1,
        p2,
        connectionstyle=f"arc3,rad={rad}",
        arrowstyle="-|>,head_length=6.0,head_width=3.5",
        color=color,
        linewidth=lw,
        linestyle=ls,
        zorder=zorder,
    )
    ax.add_patch(arr)


def generate_pipeline_diagram(out_path: Path) -> None:
    font_reg, font_bold = _configure_fonts()

    fig, ax = plt.subplots(figsize=(16.5, 12.2), dpi=200)
    fig.patch.set_facecolor("#F8FAFC")
    ax.set_facecolor("#F8FAFC")
    ax.set_xlim(0.0, 16.5)
    ax.set_ylim(0.0, 12.2)
    ax.axis("off")

    # ------------------------------------------------------------------
    # Header Banner
    # ------------------------------------------------------------------
    header = FancyBboxPatch(
        (0.35, 11.24),
        15.80,
        0.74,
        boxstyle="round,pad=0.02,rounding_size=0.14",
        facecolor="#0F172A",
        edgecolor="#0F172A",
        zorder=2,
    )
    ax.add_patch(header)
    ax.text(0.60, 11.71, "行人意外風險預測系統｜單幀端到端閉環處理流程（步驟 1 ～ 13）", fontproperties=font_bold, fontsize=14.8, color="#FFFFFF", ha="left", va="center", zorder=4)
    ax.text(0.60, 11.41, "頻率分層：30 Hz 安全關鍵主線｜15 Hz 障礙物半頻＋快取｜10 Hz 盲區幾何｜單幀耗時：RTX 2070 35.7ms / Jetson TRT 24.6ms", fontproperties=font_reg, fontsize=9.2, color="#CBD5E1", ha="left", va="center", zorder=4)

    # ------------------------------------------------------------------
    # Band 1: Capture & Shared Preprocess (Steps 1 & 2)
    # ------------------------------------------------------------------
    _box(
        ax,
        2.65,
        9.82,
        7.35,
        1.14,
        "步驟 1｜取得影像與外部資訊（FrameSource・30 Hz・2.0 ms）",
        "• 來源：Sim3D / CARLA 影片 / Android USB (UVC) 或 RTSP\n"
        "• 取得：frame_bgr、frame_ts、v_ego(選配)、相機內外參 (K, h, θ)(選配)\n"
        "• 即時串流 queue(maxlen=2) 自動丟棄最舊影格，防止延遲堆積",
        "#ECFEFF",
        "#0891B2",
        font_bold,
        font_reg,
        title_color="#164E63",
    )

    _box(
        ax,
        10.55,
        9.82,
        5.60,
        1.14,
        "步驟 2｜共用影像前處理（30 Hz・1.0 ms）",
        "• Letterbox Resize ＋ 正規化 ＋ HWC → CHW 轉張量\n"
        "• 雙解析度輸出：1280 給行人姿態模型、640 給障礙物偵測",
        "#F0F9FF",
        "#0284C7",
        font_bold,
        font_reg,
        title_color="#0C4A6E",
    )
    _arrow(ax, (10.03, 10.39), (10.52, 10.39), color="#0284C7", lw=2.0)

    # Fork from Step 2 to Pedestrian & Obstacle branches
    ax.plot([13.35, 13.35], [9.80, 9.52], color="#334155", linewidth=1.8, zorder=4)
    ax.plot([5.88, 13.35], [9.52, 9.52], color="#334155", linewidth=1.8, zorder=4)
    _arrow(ax, (5.88, 9.52), (5.88, 9.28), color="#2563EB", lw=1.9)
    _arrow(ax, (12.85, 9.52), (12.85, 9.28), color="#EA580C", lw=1.9)
    ax.text(
        9.40,
        9.52,
        "分流雙路辨識：分出「行人」與「障礙物」",
        fontproperties=font_bold,
        fontsize=8.2,
        color="#0F172A",
        ha="center",
        va="center",
        bbox=dict(boxstyle="round,pad=0.18", fc="#E2E8F0", ec="#94A3B8", lw=0.9),
        zorder=6,
    )

    # ------------------------------------------------------------------
    # Band 2: Dual Detection, Quality Gates, & Tracker Lists (Steps 3-6.1)
    # ------------------------------------------------------------------
    # Left Branch: Pedestrian
    _box(
        ax,
        2.65,
        8.12,
        6.45,
        1.14,
        "步驟 3a, 4a, 5｜行人辨識＋品質閘＋正規化（30 Hz・18.2 ms）",
        "• YOLO11n-pose (imgsz=1280) 輸出 person bbox ＋ 17×(x, y, conf)\n"
        "• 幽靈骨架閘：平均 conf < 0.30 或展開 <= 5px 丟棄；標記 118px 身高閘\n"
        "• 步驟 5 座標正規化：kps ÷ (W, H) 入庫，保留像素版供接地點與繪圖",
        "#EFF6FF",
        "#2563EB",
        font_bold,
        font_reg,
        title_color="#1E3A8A",
    )
    _arrow(ax, (5.88, 8.10), (5.88, 7.86), color="#2563EB", lw=1.9)
    _box(
        ax,
        2.65,
        6.78,
        6.45,
        1.06,
        "步驟 6 & 6.1｜錄入 PedestrianTracker 清單（ByteTrack・0.2 ms）",
        "• 高分 (>=0.45) / 低分 (0.15~0.45) 兩階段 IoU 匹配，維護 20 幀骨架 Buffer\n"
        "• 75 幀長時記憶（同時暴露 ACTIVE / COASTING / OCCLUDED 給模組 4A）\n"
        "• 計算運動學：EMA 速度 v、標準差 σ、移動角 heading、肩髖朝向 facing",
        "#DBEAFE",
        "#1D4ED8",
        font_bold,
        font_reg,
        title_color="#1E3A8A",
    )

    # Right Branch: Obstacles
    _box(
        ax,
        9.55,
        8.12,
        6.60,
        1.14,
        "步驟 3b & 4b｜車輛／障礙物辨識＋過濾（15 Hz 半頻・3.0 ms）",
        "• YOLO11n (imgsz=640) 偵測 bicycle / car / motorcycle / bus / truck\n"
        "• 奇數幀沿用上一幀快取並標記 stale=True（防畫面閃爍）\n"
        "• 濾除底部中央自車引擎蓋誤判（cy > 0.78H 且 0.25W < cx < 0.75W）",
        "#FFF7ED",
        "#EA580C",
        font_bold,
        font_reg,
        title_color="#9A3412",
    )
    _arrow(ax, (12.85, 8.10), (12.85, 7.86), color="#EA580C", lw=1.9)
    _box(
        ax,
        9.55,
        6.78,
        6.60,
        1.06,
        "步驟 6.0｜錄入 ObstacleTracker 清單（IoU 關聯）",
        "• 賦予穩定 obstacle_id，跨幀保存 has_person 與 latent_id 綁定關係\n"
        "• 結合車速補償連 15 幀位移 (<0.3m, <0.2m/s) 判定靜態 / 動態\n"
        "• 走廊內障礙物直接計算本體碰撞風險 TTC_obs（靜態 Y/v_ego；動態 D/Δv）",
        "#FFEDD5",
        "#C2410C",
        font_bold,
        font_reg,
        title_color="#9A3412",
    )

    # Arrows down to Step 7 Geometry
    _arrow(ax, (5.88, 6.76), (5.88, 6.42), color="#0D9488", lw=1.9)
    _arrow(ax, (11.10, 6.76), (11.10, 6.42), color="#0D9488", lw=1.9)

    # ------------------------------------------------------------------
    # Band 3: Geometry IPM & 2.5D Footprint (Step 7) + Step 13 Fallback
    # ------------------------------------------------------------------
    _box(
        ax,
        2.65,
        5.32,
        10.05,
        1.08,
        "步驟 7｜模組 3：接地點 IPM 測距 ＋ 尺寸先驗防呆 ＋ 2.5D Footprint（0.3 ms）",
        "• 行人腳踝(15,16)/底邊與障礙物底邊透過 PinholeIPM 轉為鳥瞰公尺座標 (X, Y)\n"
        "• 尺寸先驗交叉校驗（Y_prior）：兩者偏差 > 20%（如路緣石遮擋／上坡）時防禦性取較近值\n"
        "• 結合 v_ego 自車運動補償 ΔY = v_ego·Δt，並為障礙物生成地面佔據多邊形 footprint_bev",
        "#F0FDFA",
        "#0D9488",
        font_bold,
        font_reg,
        title_color="#115E59",
    )

    _box(
        ax,
        13.00,
        5.32,
        3.15,
        1.08,
        "步驟 13｜無內參旁路",
        "缺相機內參 (K, h, θ)：\n切「降級幾何模式」\n改畫 2D 扇區（禁出 m/s）\n跳過下方 BEV 推算直達輸出",
        "#F1F5F9",
        "#64748B",
        font_bold,
        font_reg,
        ls="--",
        title_color="#334155",
        body_size=7.4,
    )
    _arrow(ax, (12.73, 5.86), (12.97, 5.86), color="#64748B", lw=1.5, ls="--")

    # Distribution bus clearly originating from Step 7 bottom (x=7.68) to the 3 parallel modules
    ax.plot([7.68, 7.68], [5.30, 5.14], color="#0D9488", linewidth=1.9, zorder=4)
    ax.plot([4.77, 14.02], [5.14, 5.14], color="#0D9488", linewidth=1.9, zorder=4)
    _arrow(ax, (4.77, 5.14), (4.77, 4.96), color="#4F46E5", lw=1.9)
    _arrow(ax, (9.40, 5.14), (9.40, 4.96), color="#D97706", lw=1.9)
    _arrow(ax, (14.02, 5.14), (14.02, 4.96), color="#CA8A04", lw=1.9)

    # ------------------------------------------------------------------
    # Band 4: Parallel Computation Modules (Steps 8, 6.2-6.3, 9-9.1)
    # ------------------------------------------------------------------
    _box(
        ax,
        2.65,
        3.56,
        4.25,
        1.38,
        "步驟 8 & 8.1｜模組 4B：ST-GCN (30 Hz)",
        "• 有效目標堆疊為 Batch (N, 3, 20, 17, 1)\n"
        "• 推論過街機率 p_cross ＋ 16 幀未來軌跡\n"
        "• 相對骨盆錨定（0~0.53s）銜接 BEV\n"
        "  速度線性外推（0.53~6s）→ T1 雙層 TTC",
        "#EEF2FF",
        "#4F46E5",
        font_bold,
        font_reg,
        title_color="#312E81",
        title_size=9.3,
        body_size=7.6,
    )

    _box(
        ax,
        7.27,
        3.56,
        4.26,
        1.38,
        "步驟 6.2 & 6.3｜模組 4A：隱性行人 L",
        "• 連 3 幀遮蔽且觀測 >= 5 幀 → P→L 轉化\n"
        "• 相對障礙物錨定 ΔL0 = L0 - O_ref(t0)\n"
        "• 算出口點 E、[t_exit]、[t_corridor] → T2\n"
        "• 背離設 DORMANT｜1.5σ 接回｜>2.5s 死",
        "#FEF3C7",
        "#D97706",
        font_bold,
        font_reg,
        lw=2.0,
        ls="--",
        title_color="#92400E",
        title_size=9.3,
        body_size=7.6,
    )

    _box(
        ax,
        11.90,
        3.56,
        4.25,
        1.38,
        "步驟 9 & 9.1｜模組 4A：盲區與 T3",
        "• 10 Hz 自車原點對 footprint 投 30m 盲區\n"
        "• 選臨車道轉角 C(Xc, Yc)（t_ego <= 2.5s）\n"
        "• 雙向區間閘 [v_low, v_high] ∩ [0.8, 4.0]\n"
        "• 獨立於 L，產出 T3 hypo_level 與 v_req",
        "#FEF9C3",
        "#CA8A04",
        font_bold,
        font_reg,
        title_color="#854D0E",
        title_size=9.3,
        body_size=7.6,
    )

    # Merge into Step 10 State Machine
    _arrow(ax, (4.77, 3.54), (4.77, 3.22), color="#DC2626", lw=1.9)
    _arrow(ax, (9.40, 3.54), (9.40, 3.22), color="#D97706", lw=1.9)
    _arrow(ax, (14.02, 3.54), (14.02, 3.22), color="#CA8A04", lw=1.9)

    # ------------------------------------------------------------------
    # Band 5: Risk State Machine & Output Rendering (Steps 10, 11, 12)
    # ------------------------------------------------------------------
    _box(
        ax,
        2.65,
        2.16,
        13.50,
        1.04,
        "步驟 10｜模組 5：三級階梯風險狀態機聚合（30 Hz・0.2 ms）",
        "• 彙整 T1(P 與 O 本體)、T2(隱性 L)、T3(盲區 O.hypo) → 執行遲滯防抖（2f 升紅 / 5f 降黃 / 1.0s 冷卻）；無車速自動切「意圖模式（上限黃）」\n"
        "• 嚴格優先序聚合：ALERT (T1 紅) > CAUTION_BLIND (T2) > CAUTION_BLIND (T3) > CAUTION_TRACK (T1 黃) > TRACK_WATCH > CRUISE ＋ 單聲道語音仲裁",
        "#FEF2F2",
        "#DC2626",
        font_bold,
        font_reg,
        lw=2.1,
        title_color="#991B1B",
    )

    _arrow(ax, (9.40, 2.14), (9.40, 1.88), color="#0F172A", lw=2.0)

    _box(
        ax,
        2.65,
        0.82,
        13.50,
        1.04,
        "步驟 11 & 12｜模組 6：HUD / BEV 視覺化渲染 ＋ 檔案／CSV 日誌輸出（~7.0 ms）",
        "• 左視窗疊圖：行人骨架、16 幀軌跡、T1 紅閃框 / T2 2Hz 黃虛線框＋出口 E 倒數 Badge / T3 靜態黃扇區；右視窗繪製即時 BEV 公尺雷達\n"
        "• 輸出 GUI 畫面或寫入影片檔；每幀紀錄 state_log.csv（state, tier, p, ttc, t_exit, v_req, voice）；每 1 Hz 彙整各模組 timings 耗時",
        "#1E293B",
        "#0F172A",
        font_bold,
        font_reg,
        lw=2.0,
        title_color="#F8FAFC",
        body_color="#E2E8F0",
    )

    # ------------------------------------------------------------------
    # Closed-Loop Return Rail (Left Sidebar -> Back to Step 1)
    # ------------------------------------------------------------------
    # Exit bottom of Step 11/12 -> left to x=1.35 -> up through Persistent Memory -> right into Step 1
    rail_color = "#0F766E"
    ax.plot([9.40, 9.40], [0.80, 0.44], color=rail_color, linewidth=2.4, zorder=4)
    ax.plot([9.40, 1.35], [0.44, 0.44], color=rail_color, linewidth=2.4, zorder=4)
    _arrow(ax, (1.35, 0.44), (1.35, 4.10), color=rail_color, lw=2.4)
    ax.text(
        5.35,
        0.58,
        "準備進入下一影格（frame_idx + 1）：將本幀更新後之追蹤與狀態記憶帶入下一輪迴圈",
        fontproperties=font_bold,
        fontsize=8.1,
        color="#0F766E",
        ha="center",
        va="center",
        zorder=5,
    )

    _box(
        ax,
        0.35,
        4.14,
        2.00,
        3.40,
        "跨幀持久記憶\n（帶入下一幀）",
        "1. PedestrianTracker\n"
        "   20 幀骨架＋75 幀\n"
        "   遮蔽歷史與速度\n\n"
        "2. ObstacleTracker\n"
        "   穩定 ID ＋ 15Hz\n"
        "   快取 ＋ has_person\n\n"
        "3. 隱性行人 L 清單\n"
        "   相對偏移 ΔL0, v, σ\n\n"
        "4. 狀態機遲滯記憶\n"
        "   確認幀計數＋冷卻",
        "#F0FDFA",
        "#0F766E",
        font_bold,
        font_reg,
        lw=2.0,
        title_color="#115E59",
        body_color="#134E4A",
        title_size=9.2,
        body_size=7.4,
    )

    ax.plot([1.35, 1.35], [7.56, 10.39], color=rail_color, linewidth=2.4, zorder=4)
    _arrow(ax, (1.35, 10.39), (2.62, 10.39), color=rail_color, lw=2.4)
    ax.text(
        1.48,
        9.15,
        "下一幀\n迴圈",
        fontproperties=font_bold,
        fontsize=8.3,
        color="#0F766E",
        ha="left",
        va="center",
        bbox=dict(boxstyle="round,pad=0.14", fc="#F0FDFA", ec="#5EEAD4", lw=0.8),
        zorder=5,
    )

    # Loop termination note at bottom right
    ax.text(
        16.15,
        0.44,
        "迴圈終止條件：串流結束或連續 5 次 cap.read() 失敗 → 關閉 VideoWriter 與 state_log.csv 收尾",
        fontproperties=font_reg,
        fontsize=8.0,
        color="#64748B",
        ha="right",
        va="center",
        zorder=5,
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200, bbox_inches="tight", pad_inches=0.15, facecolor=fig.get_facecolor())
    plt.close(fig)


if __name__ == "__main__":
    target = Path(__file__).resolve().parent / "frame_pipeline_loop.png"
    generate_pipeline_diagram(target)
    print("generated:", target)
