"""Generate an illustrative Traditional Chinese visual diagram for docs/03_風險狀態機與幾何演算法.md."""

from __future__ import annotations

from pathlib import Path
from typing import Optional, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle


def _configure_fonts() -> Tuple[FontProperties, FontProperties]:
    # Family-name fallback allows Microsoft JhengHei for CJK + DejaVu Sans for <=, >=, in, empty-set
    plt.rcParams["font.family"] = "sans-serif"
    plt.rcParams["font.sans-serif"] = ["Microsoft JhengHei", "DejaVu Sans", "Segoe UI Symbol"]
    plt.rcParams["axes.unicode_minus"] = False
    return FontProperties(weight="normal"), FontProperties(weight="bold")


def _panel(
    ax: plt.Axes,
    x: float,
    y: float,
    w: float,
    h: float,
    title: str,
    font_bold: FontProperties,
    bg: str = "#FFFFFF",
    edge: str = "#CBD5E1",
    tag: Optional[str] = None,
    tag_color: str = "#475569",
    font_reg: Optional[FontProperties] = None,
) -> None:
    box = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.02,rounding_size=0.14",
        facecolor=bg,
        edgecolor=edge,
        linewidth=1.5,
        zorder=1,
    )
    ax.add_patch(box)
    ax.text(
        x + 0.18,
        y + h - 0.21,
        title,
        fontproperties=font_bold,
        fontsize=10.8,
        color="#0F172A",
        va="center",
        ha="left",
        zorder=4,
    )
    if tag:
        ax.text(
            x + w - 0.18,
            y + h - 0.21,
            tag,
            fontproperties=font_reg or font_bold,
            fontsize=8.3,
            color=tag_color,
            va="center",
            ha="right",
            zorder=4,
        )


def _card(
    ax: plt.Axes,
    x: float,
    y: float,
    w: float,
    h: float,
    title: str,
    subtitle: str,
    bg: str,
    edge: str,
    font_bold: FontProperties,
    font_reg: FontProperties,
    lw: float = 2.0,
    ls: str = "-",
    title_color: str = "#0F172A",
    sub_color: str = "#334155",
    title_size: float = 10.0,
    sub_size: float = 8.2,
) -> None:
    box = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.015,rounding_size=0.10",
        facecolor=bg,
        edgecolor=edge,
        linewidth=lw,
        linestyle=ls,
        zorder=3,
    )
    ax.add_patch(box)
    cy = y + h * 0.5
    if subtitle:
        ax.text(x + w * 0.5, cy + h * 0.23, title, fontproperties=font_bold, fontsize=title_size, color=title_color, ha="center", va="center", zorder=5)
        ax.text(x + w * 0.5, cy - h * 0.16, subtitle, fontproperties=font_reg, fontsize=sub_size, color=sub_color, ha="center", va="center", linespacing=1.28, zorder=5)
    else:
        ax.text(x + w * 0.5, cy, title, fontproperties=font_bold, fontsize=title_size, color=title_color, ha="center", va="center", zorder=5)


def _arrow(
    ax: plt.Axes,
    p1: Tuple[float, float],
    p2: Tuple[float, float],
    color: str = "#334155",
    rad: float = 0.0,
    lw: float = 1.6,
    ls: str = "-",
    zorder: int = 4,
) -> None:
    arr = FancyArrowPatch(
        p1,
        p2,
        connectionstyle=f"arc3,rad={rad}",
        arrowstyle="-|>,head_length=5.5,head_width=3.3",
        color=color,
        linewidth=lw,
        linestyle=ls,
        zorder=zorder,
    )
    ax.add_patch(arr)


def generate_diagram(out_path: Path) -> None:
    font_reg, font_bold = _configure_fonts()

    fig, ax = plt.subplots(figsize=(16.5, 10.6), dpi=200)
    fig.patch.set_facecolor("#F8FAFC")
    ax.set_facecolor("#F8FAFC")
    ax.set_xlim(0.0, 16.5)
    ax.set_ylim(0.0, 10.6)
    ax.axis("off")

    # ------------------------------------------------------------------
    # Header Banner
    # ------------------------------------------------------------------
    header = FancyBboxPatch(
        (0.35, 9.60),
        15.80,
        0.74,
        boxstyle="round,pad=0.02,rounding_size=0.14",
        facecolor="#0F172A",
        edgecolor="#0F172A",
        zorder=2,
    )
    ax.add_patch(header)
    ax.text(
        0.60,
        10.06,
        "行人意外風險預測系統｜三級階梯風險狀態機總覽（T1 / T2 / T3）",
        fontproperties=font_bold,
        fontsize=14.8,
        color="#FFFFFF",
        va="center",
        ha="left",
        zorder=4,
    )
    ax.text(
        0.60,
        9.76,
        "設計鐵律：顏色代表確認程度（僅當前幀真實觀測者可升紅燈）｜聲音代表緊迫程度｜雙向速度區間閘防貼車道漏報",
        fontproperties=font_reg,
        fontsize=9.4,
        color="#CBD5E1",
        va="center",
        ha="left",
        zorder=4,
    )

    # ------------------------------------------------------------------
    # Zone 1: T1 Explicit State Machine (Top-Left)
    # ------------------------------------------------------------------
    _panel(
        ax,
        0.35,
        6.28,
        11.10,
        3.08,
        "T1｜顯性目標狀態機（顯性行人 P ＋ 障礙物本體 O）",
        font_bold,
        bg="#FFFFFF",
        edge="#CBD5E1",
        tag="★ 全系統唯二具備紅燈 ALERT 資格（O 本體無須 p_cross）",
        tag_color="#DC2626",
        font_reg=font_reg,
    )

    _card(ax, 0.62, 7.24, 2.05, 0.98, "CRUISE", "巡航常態\n常規狀態列・無聲", "#F8FAFC", "#94A3B8", font_bold, font_reg, lw=1.8, sub_color="#475569")
    _card(ax, 3.45, 7.24, 2.05, 0.98, "TRACK_WATCH", "追蹤觀察\n白框・無聲", "#FFFFFF", "#475569", font_bold, font_reg, lw=2.0)
    _card(ax, 6.28, 7.24, 2.15, 0.98, "CAUTION_TRACK", "顯性黃燈警戒\n實線黃框・單短嗶", "#FEF3C7", "#D97706", font_bold, font_reg, lw=2.2, title_color="#92400E")
    _card(ax, 9.15, 7.24, 2.05, 0.98, "ALERT", "緊急紅燈警報\n紅框 5Hz 閃・急促連音", "#FEE2E2", "#DC2626", font_bold, font_reg, lw=2.8, title_color="#991B1B")

    # Forward escalation arrows (top)
    _arrow(ax, (1.80, 8.25), (4.30, 8.25), color="#1E293B", rad=-0.25, lw=1.7)
    ax.text(3.05, 8.66, "TTC <= 6.0s\n（或高 p_cross 觀察）", fontproperties=font_reg, fontsize=7.9, color="#1E293B", ha="center", va="center", bbox=dict(boxstyle="round,pad=0.14", fc="#FFFFFF", ec="none", alpha=0.95), zorder=6)

    _arrow(ax, (4.65, 8.25), (7.20, 8.25), color="#B45309", rad=-0.25, lw=1.8)
    ax.text(5.92, 8.70, "連續 3 幀滿足黃區\nP：TTC <= 3.0s 或 (p >= 0.70 且 TTC <= 4.0s)\nO：走廊內 TTC_obs <= 3.0s", fontproperties=font_reg, fontsize=7.3, color="#92400E", ha="center", va="center", bbox=dict(boxstyle="round,pad=0.14", fc="#FFFBEB", ec="#FDE68A", lw=0.8), zorder=6)

    _arrow(ax, (7.50, 8.25), (10.08, 8.25), color="#DC2626", rad=-0.25, lw=2.0)
    ax.text(8.85, 8.70, "連續 2 幀滿足紅區\nP：TTC <= 1.5s 且 p >= 0.50\nO：走廊內 TTC_obs <= 1.5s（免 p）", fontproperties=font_reg, fontsize=7.3, color="#991B1B", ha="center", va="center", bbox=dict(boxstyle="round,pad=0.14", fc="#FEF2F2", ec="#FECACA", lw=0.8), zorder=6)

    # Hysteresis return arrows (bottom dashed)
    _arrow(ax, (10.08, 7.21), (7.50, 7.21), color="#DC2626", rad=-0.23, lw=1.5, ls="--")
    ax.text(8.85, 6.62, "連續 5 幀 TTC > 1.9s 或消失\n（降階冷卻 1.0s，除非 TTC <= 1.0s）", fontproperties=font_reg, fontsize=7.3, color="#991B1B", ha="center", va="center", zorder=6)

    _arrow(ax, (7.20, 7.21), (4.65, 7.21), color="#B45309", rad=-0.23, lw=1.5, ls="--")
    ax.text(5.92, 6.62, "連續 10 幀 TTC > 3.4s\n（或橫向離走廊 > +0.5m 快速降階）", fontproperties=font_reg, fontsize=7.3, color="#92400E", ha="center", va="center", zorder=6)

    _arrow(ax, (4.30, 7.21), (1.80, 7.21), color="#475569", rad=-0.23, lw=1.4, ls="--")
    ax.text(3.05, 6.62, "連續 15 幀 TTC > 6.0s\n或離開偵測範圍", fontproperties=font_reg, fontsize=7.3, color="#475569", ha="center", va="center", zorder=6)

    # ------------------------------------------------------------------
    # Zone 2: T2 Latent Pedestrian L Lifecycle (Mid-Left)
    # ------------------------------------------------------------------
    _panel(
        ax,
        0.35,
        2.56,
        5.82,
        3.48,
        "T2｜隱性行人 L 生命週期",
        font_bold,
        bg="#FFFFFF",
        edge="#CBD5E1",
        tag="上限黃燈｜匯入優先序第 2 級",
        tag_color="#B45309",
        font_reg=font_reg,
    )

    _card(ax, 0.56, 4.10, 1.54, 0.94, "顯性行人 P", "真實觀測 >= 5 幀\n記錄乾淨速度 v, σ", "#FFFFFF", "#475569", font_bold, font_reg, lw=1.8, title_size=9.3, sub_size=7.6)
    _card(ax, 3.42, 4.04, 2.52, 1.06, "隱性行人 L（2Hz 黃虛線）", "相對錨定：L(t) = O_ref(t) + ΔL0 + v·Δt\n算出出口點 E、t_exit 與 t_corridor", "#FEF3C7", "#D97706", font_bold, font_reg, lw=2.3, ls="--", title_color="#92400E", title_size=9.2, sub_size=7.4)

    _arrow(ax, (2.14, 4.78), (3.38, 4.78), color="#D97706", rad=-0.16, lw=1.8)
    ax.text(2.76, 5.36, "連續 3 幀滿足遮蔽\n重疊 >= 30%｜信心 < 0.3｜進 Footprint", fontproperties=font_reg, fontsize=7.4, color="#92400E", ha="center", va="center", bbox=dict(boxstyle="round,pad=0.14", fc="#FFFBEB", ec="#FDE68A", lw=0.7), zorder=6)

    _arrow(ax, (3.38, 4.30), (2.14, 4.30), color="#15803D", rad=-0.18, lw=1.7)
    ax.text(2.76, 3.80, "重現落入 1.5σ → 接回原 ID（L→P）", fontproperties=font_bold, fontsize=7.5, color="#15803D", ha="center", va="center", zorder=6)

    _card(ax, 3.42, 2.74, 2.52, 0.78, "DORMANT / 逾時死亡", "v·n_road <= 0（背離）或 遮蔽 > 2.5s\n→ 不警示、has_person=false 退回 T3", "#F1F5F9", "#64748B", font_bold, font_reg, lw=1.5, title_size=8.6, sub_size=7.1)
    _arrow(ax, (4.68, 4.01), (4.68, 3.55), color="#64748B", lw=1.6, ls="--")

    t2_box = FancyBboxPatch((0.56, 2.74), 2.66, 0.86, boxstyle="round,pad=0.02,rounding_size=0.10", facecolor="#FFFBEB", edgecolor="#FCD34D", linewidth=1.2, zorder=3)
    ax.add_patch(t2_box)
    ax.text(
        0.67,
        3.17,
        "T2 緊迫分級：\n• 高：t_ego 落在 [t_c]（連短音＋強語音）\n• 中：人先過/裕度<0.3s（單嗶＋語音）\n• 低：車先過 >= 0.3s（僅標 E，無聲）",
        fontproperties=font_reg,
        fontsize=7.0,
        color="#78350F",
        va="center",
        ha="left",
        linespacing=1.28,
        zorder=5,
    )

    # ------------------------------------------------------------------
    # Zone 3: T3 Blind-Spot Interval Speed Gate (Mid-Center)
    # ------------------------------------------------------------------
    _panel(
        ax,
        6.40,
        2.56,
        5.05,
        3.48,
        "T3｜盲區假設突圍 O.hypo",
        font_bold,
        bg="#FFFFFF",
        edge="#CBD5E1",
        tag="獨立於 L・上限黃燈",
        tag_color="#B45309",
        font_reg=font_reg,
    )

    formula_card = FancyBboxPatch((6.58, 4.62), 4.68, 0.98, boxstyle="round,pad=0.02,rounding_size=0.10", facecolor="#FFFBEB", edgecolor="#F59E0B", linewidth=1.3, zorder=3)
    ax.add_patch(formula_card)
    ax.text(
        6.70,
        5.11,
        "1. 盲區射線投射 → 臨車道極值轉角 C(Xc, Yc)（僅測 t_ego <= 2.5s）\n"
        "2. 碰撞速度區間：v_low = d/(t_ego + h_ego) ， v_high = (d + W_corr)/t_ego\n"
        "3. 與人類可行速度帶求交集：I = [v_low, v_high] ∩ [0.8, 4.0] m/s",
        fontproperties=font_reg,
        fontsize=7.35,
        color="#78350F",
        va="center",
        ha="left",
        linespacing=1.36,
        zorder=5,
    )

    # Piecewise visual speed band so every zone & tick label has generous width
    by, bh = 3.48, 0.44
    zone_specs = [
        (6.58, 7.28, "#E2E8F0", "< 0.8\n太慢", "0.8"),
        (7.28, 7.98, "#FEF9C3", "T3 低", "1.0"),
        (7.98, 9.54, "#FDE68A", "", "2.5"),
        (9.54, 10.56, "#FEF9C3", "T3 低 (2.5~4.0)", "4.0"),
        (10.56, 11.26, "#E2E8F0", "> 4.0\n太快", None),
    ]
    for xa, xb, col, lbl, right_tick in zone_specs:
        rect = Rectangle((xa, by), xb - xa, bh, facecolor=col, edgecolor="#64748B", linewidth=1.0, zorder=3)
        ax.add_patch(rect)
        if lbl:
            ax.text(0.5 * (xa + xb), by + bh * 0.5, lbl, fontproperties=font_reg, fontsize=7.0, color="#1E293B", ha="center", va="center", zorder=5)
        if right_tick is not None:
            ax.plot([xb, xb], [by - 0.05, by], color="#334155", linewidth=1.1, zorder=5)
            ax.text(xb, by - 0.17, right_tick, fontproperties=font_reg, fontsize=7.5, color="#334155", ha="center", va="center", zorder=5)
    ax.text(11.24, by - 0.17, "m/s", fontproperties=font_reg, fontsize=7.3, color="#334155", ha="right", va="center", zorder=5)

    # Highlight 1.3 m/s inside the [1.0, 2.5] segment; label T3 Mid cleanly to its right
    x_typ = 8.34
    ax.plot([x_typ, x_typ], [by - 0.05, by + bh + 0.14], color="#DC2626", linewidth=2.0, zorder=6)
    ax.text(x_typ, by - 0.17, "1.3", fontproperties=font_bold, fontsize=7.6, color="#DC2626", ha="center", va="center", zorder=6)
    ax.text(8.98, by + bh * 0.5, "T3 中 (1.0~2.5)", fontproperties=font_reg, fontsize=7.0, color="#1E293B", ha="center", va="center", zorder=5)
    ax.scatter([x_typ], [by + bh + 0.18], marker="*", s=110, color="#DC2626", zorder=7)
    ax.text(x_typ + 0.18, by + bh + 0.21, "含 1.3 m/s → T3 高（加深扇區＋短嗶）", fontproperties=font_bold, fontsize=7.6, color="#B91C1C", ha="left", va="center", zorder=7)

    ax.text(
        8.92,
        2.85,
        "• 若 I 為空集：物理不可能 → 不畫不報　• 區間式納入走廊寬 2.4m，消除貼車道 d<0.5m 漏報",
        fontproperties=font_reg,
        fontsize=7.3,
        color="#334155",
        ha="center",
        va="center",
        zorder=5,
    )

    # ------------------------------------------------------------------
    # Zone 4: Global Priority Aggregation Ladder (Right Column)
    # ------------------------------------------------------------------
    _panel(
        ax,
        11.75,
        2.56,
        4.40,
        6.80,
        "全域聚合優先序（嚴格排序）",
        font_bold,
        bg="#FFFFFF",
        edge="#CBD5E1",
        font_reg=font_reg,
    )

    ladder = [
        ("1. ALERT（T1 紅燈）", "顯性 P／障礙物 O 本體｜紅框 5Hz 閃＋急促連音", "#FEE2E2", "#DC2626", "#991B1B", "-"),
        ("2. CAUTION_BLIND（T2 隱性）", "真實歷史轉化之 L｜黃虛線 2Hz 閃＋出口倒數", "#FEF3C7", "#D97706", "#92400E", "--"),
        ("3. CAUTION_BLIND（T3 盲區）", "幾何盲區假設 O.hypo｜靜態半透明黃扇區", "#FEF9C3", "#CA8A04", "#854D0E", "-"),
        ("4. CAUTION_TRACK（T1 黃燈）", "P/O 中遠期預警或意圖模式｜實線黃框＋單短嗶", "#FFFBEB", "#EAB308", "#854D0E", "-"),
        ("5. TRACK_WATCH（觀察）", "遠距追蹤或高意圖待確認｜白框・無聲", "#FFFFFF", "#475569", "#1E293B", "-"),
        ("6. CRUISE（巡航）", "無進入走廊風險目標｜常規狀態列・無聲", "#F1F5F9", "#94A3B8", "#475569", "-"),
    ]
    top_y = 8.16
    for idx, (t_str, s_str, bg_c, ed_c, tc, ls_style) in enumerate(ladder):
        cy = top_y - idx * 0.96
        _card(
            ax,
            12.00,
            cy,
            3.90,
            0.70,
            t_str,
            s_str,
            bg_c,
            ed_c,
            font_bold,
            font_reg,
            lw=2.0 if idx < 3 else 1.5,
            ls=ls_style,
            title_color=tc,
            sub_color="#334155",
            title_size=9.2,
            sub_size=7.2,
        )
        if idx < len(ladder) - 1:
            ax.text(13.95, cy - 0.13, "▲ 優先於", fontproperties=font_reg, fontsize=6.9, color="#64748B", ha="center", va="center", zorder=5)

    ax.text(
        13.95,
        2.84,
        "視覺與語音解耦：\n畫面上各目標各自畫框；語音只播最高級單一指令",
        fontproperties=font_bold,
        fontsize=7.6,
        color="#0F172A",
        ha="center",
        va="center",
        linespacing=1.30,
        bbox=dict(boxstyle="round,pad=0.16", fc="#E2E8F0", ec="#94A3B8", lw=0.9),
        zorder=5,
    )

    # Clean direct / curved arrows matching exact target ranks in Global Priority Funnel
    _arrow(ax, (11.45, 8.51), (11.96, 8.51), color="#DC2626", lw=2.0)
    _arrow(ax, (11.45, 7.15), (11.96, 5.65), color="#D97706", rad=-0.12, lw=1.6, ls="--")
    _arrow(ax, (11.45, 4.30), (11.96, 6.59), color="#CA8A04", rad=0.14, lw=1.8)
    ax.text(11.60, 8.65, "T1", fontproperties=font_bold, fontsize=7.2, color="#DC2626", ha="center", va="center", zorder=6)

    # ------------------------------------------------------------------
    # Zone 5: Degraded Modes Safety Guardrails (Bottom Strip)
    # ------------------------------------------------------------------
    _panel(
        ax,
        0.35,
        0.26,
        7.75,
        2.06,
        "退化模式 A｜意圖模式（缺車速 v_ego = None｜F6）",
        font_bold,
        bg="#FFF7ED",
        edge="#FB923C",
        tag="上限黃燈・100% 不出紅燈",
        tag_color="#C2410C",
        font_reg=font_reg,
    )
    ax.text(
        0.55,
        1.12,
        "• 無法計算 TTC、t_ego、v_req，T2 與 T3 標記為 DEGRADED（Badge 顯示「意圖模式」）\n"
        "• 僅依賴顯性行人 P：p_cross >= 0.70 且腳底落入預設畫面走廊 ROI 連續 3 幀 → 升為 CAUTION_TRACK（黃燈）\n"
        "• 退出條件：p_cross < 0.35 持續 10 幀或離開走廊 ROI → 降回 TRACK_WATCH（安全上限：絕不誤觸紅燈）",
        fontproperties=font_reg,
        fontsize=8.0,
        color="#7C2D12",
        va="center",
        ha="left",
        linespacing=1.42,
        zorder=5,
    )

    _panel(
        ax,
        8.35,
        0.26,
        7.80,
        2.06,
        "退化模式 B｜降級幾何模式（缺相機內參 K, h, θ｜F7）",
        font_bold,
        bg="#F1F5F9",
        edge="#64748B",
        tag="嚴禁輸出公尺(m)或秒數(s)",
        tag_color="#334155",
        font_reg=font_reg,
    )
    ax.text(
        8.55,
        1.12,
        "• 無法執行 IPM 鳥瞰投影：改以畫面底邊中心 (W/2, H) 對障礙物左右角投射 2D 畫面扇區\n"
        "• 畫面角落灰框提示「評估降級：未校準」，Badge 統一標示「未校準」（不覆蓋既有紅燈資格設計）\n"
        "• 安全鐵律：UI Badge 與 state_log.csv 欄位嚴禁出現任何未校準的公尺（m）或秒數（s）數值",
        fontproperties=font_reg,
        fontsize=8.0,
        color="#1E293B",
        va="center",
        ha="left",
        linespacing=1.42,
        zorder=5,
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200, bbox_inches="tight", pad_inches=0.15, facecolor=fig.get_facecolor())
    plt.close(fig)


if __name__ == "__main__":
    target = Path(__file__).resolve().parent / "risk_state_machine.png"
    generate_diagram(target)
    print("generated:", target)
