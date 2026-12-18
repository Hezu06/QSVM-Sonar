# -*- coding: utf-8 -*-
"""Tạo 6 hình audit cho báo cáo (300 dpi, nhãn tiếng Việt).

Chỉ đọc kết quả đã lưu trong ``results/`` và chỉ ghi PNG vào
``BAO_CAO_NOP/02_Figures/``. Không chạy lại thực nghiệm, không sửa CSV,
báo cáo hay slide.

Chạy từ thư mục gốc dự án::

    python -m sonar_qsvm.make_audit_figures

Sản phẩm
--------
- fig_audit_nested_blocked.png : sơ đồ nested 5-fold x 5-fold và blocked CV.
- fig_audit_grid_bias.png      : bản sao fig_selection_bias_grid.png.
- fig_audit_random_blocked.png : bản sao fig_random_vs_blocked.png.
- fig_cka_gamma.png            : dùng tên hiện có, làm mới từ
                                 fig_cka_gamma_labels.png (giữ một tệp CKA).
- fig_audit_positive_control.png : oracle + top-3/top-10 Q/R + tham chiếu 145D.
- fig_audit_ablation.png       : Full, chỉ RY, RBF gamma=0.25/1.30 dưới P2.
"""

from __future__ import annotations

import ast
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle
from matplotlib.text import Text
import numpy as np
import pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = ROOT / "results"
FIG_DIR = ROOT / "BAO_CAO_NOP" / "02_Figures"
DPI = 300

Q_COLOR = "#1565c0"
R_COLOR = "#e65100"
INK = "#102027"
MUTED = "#455a64"

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.unicode_minus": False,
        "figure.facecolor": "white",
        "savefig.facecolor": "white",
    }
)


# --------------------------------------------------------------------- helpers
def _arr(cell) -> np.ndarray:
    """Đọc ô CSV chứa list số thành mảng float."""
    return np.asarray(ast.literal_eval(str(cell)), dtype=float)


def _save(fig, path: Path) -> tuple[int, int]:
    fig.savefig(path, dpi=DPI)
    plt.close(fig)
    with Image.open(path) as im:
        return im.size


def _check_layout(fig, name: str, min_overlap_px: int = 4) -> list[str]:
    """Kiểm tra chữ nằm ngoài hình hoặc chồng lấn nhau (chỉ text-text)."""
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    width, height = fig.canvas.get_width_height()
    items = []
    for t in fig.findobj(Text):
        if not t.get_visible() or not t.get_text().strip():
            continue
        bb = t.get_window_extent(renderer)
        items.append((t, bb))
    issues = []
    for i, (t1, b1) in enumerate(items):
        if b1.x0 < -1 or b1.y0 < -1 or b1.x1 > width + 1 or b1.y1 > height + 1:
            issues.append(f"  ngoài khung: {t1.get_text()[:50]!r}")
        for t2, b2 in items[i + 1:]:
            ix = min(b1.x1, b2.x1) - max(b1.x0, b2.x0)
            iy = min(b1.y1, b2.y1) - max(b1.y0, b2.y0)
            if ix > min_overlap_px and iy > min_overlap_px:
                issues.append(
                    f"  chồng chữ: {t1.get_text()[:35]!r} <-> "
                    f"{t2.get_text()[:35]!r} ({ix:.0f}x{iy:.0f}px)"
                )
    if issues:
        print(f"  [CẢNH BÁO layout {name}]")
        for s in issues:
            print(s)
    else:
        print(f"  layout {name}: không chồng chữ, không tràn khung")
    return issues


def copy_png(src: Path, dst: Path, dpi: int = DPI) -> tuple[int, int]:
    """Sao chép nguyên pixel PNG, đặt metadata 300 dpi và kiểm tra lại."""
    with Image.open(src) as im:
        ref = np.asarray(im.convert("RGBA"))
        out = im.copy()
    dst.parent.mkdir(parents=True, exist_ok=True)
    out.save(dst, format="PNG", dpi=(dpi, dpi))
    with Image.open(dst) as chk:
        got = np.asarray(chk.convert("RGBA"))
        size = chk.size
        got_dpi = chk.info.get("dpi")
    if not np.array_equal(ref, got):
        raise RuntimeError(f"Pixel thay đổi khi sao chép: {src} -> {dst}")
    if got_dpi is None or any(abs(v - dpi) > 1 for v in got_dpi):
        raise RuntimeError(f"DPI sai ở {dst}: {got_dpi}")
    print(f"  copy OK: {src.name} -> {dst.name} {size} dpi={got_dpi[0]:.0f}")
    return size


# ------------------------------------------------------- 1. schematic nested/blocked
def _panel(ax, x0, y0, x1, y1, fc="#f8fafc"):
    ax.add_patch(
        FancyBboxPatch(
            (x0, y0),
            x1 - x0,
            y1 - y0,
            boxstyle="round,pad=0,rounding_size=0.08",
            facecolor=fc,
            edgecolor="#b0bec5",
            linewidth=1.2,
            zorder=0,
        )
    )


def _cell(ax, x, y, w, h, fc, text=None, fs=9.0, tc=INK, weight="normal",
          ec="#37474f", lw=0.8, z=2):
    ax.add_patch(
        Rectangle((x, y), w, h, facecolor=fc, edgecolor=ec, linewidth=lw, zorder=z)
    )
    if text:
        ax.text(
            x + w / 2.0,
            y + h / 2.0,
            text,
            ha="center",
            va="center",
            fontsize=fs,
            color=tc,
            fontweight=weight,
            zorder=z + 1,
            linespacing=1.15,
        )


def _arrow(ax, p0, p1, color="#546e7a", lw=1.4, rad=0.0, style="-|>"):
    ax.add_patch(
        FancyArrowPatch(
            p0,
            p1,
            arrowstyle=style,
            mutation_scale=13,
            linewidth=lw,
            color=color,
            connectionstyle=f"arc3,rad={rad}",
            zorder=1,
            shrinkA=0,
            shrinkB=0,
        )
    )


def _flow_box(ax, x0, y0, x1, y1, lines, fs=9.2, fc="#eef4fb", ec="#78909c"):
    ax.add_patch(
        FancyBboxPatch(
            (x0, y0),
            x1 - x0,
            y1 - y0,
            boxstyle="round,pad=0,rounding_size=0.07",
            facecolor=fc,
            edgecolor=ec,
            linewidth=1.0,
            zorder=2,
        )
    )
    ax.text(
        (x0 + x1) / 2.0,
        (y0 + y1) / 2.0,
        "\n".join(lines),
        ha="center",
        va="center",
        fontsize=fs,
        color=INK,
        linespacing=1.45,
        zorder=3,
    )


def fig_nested_blocked() -> Path:
    fig = plt.figure(figsize=(14.0, 8.5))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 14.0)
    ax.set_ylim(0, 8.5)
    ax.axis("off")

    # Two panels.
    _panel(ax, 0.25, 0.35, 7.05, 8.15)
    _panel(ax, 7.25, 0.35, 13.75, 8.15)

    # ---------------------------------------------------------------- Panel A
    ax.text(0.52, 7.88, "A. Nested CV: 5 gấp ngoài × 5 gấp trong",
            fontsize=14, fontweight="bold", color=INK, va="center")
    ax.text(0.52, 7.58,
            "1. Chia 145 mẫu huấn luyện thành 5 gấp ngoài (phân tầng theo lớp).",
            fontsize=10.4, color=INK, va="center")

    # Outer folds: 5 blocks, fold 1 = validation.
    x0, x1 = 0.52, 6.78
    y0, h = 6.78, 0.52
    bw = (x1 - x0) / 5.0
    ax.text(x0 + bw * 2.5, 7.37, "116 mẫu huấn luyện ngoài",
            ha="center", va="center", fontsize=8.8, color="#1565c0")
    ax.text(x0 + bw * 0.5, 7.37, "29 mẫu kiểm tra ngoài",
            ha="center", va="center", fontsize=8.8, color="#bf360c")
    for k in range(5):
        if k == 0:
            _cell(ax, x0 + k * bw, y0, bw, h, "#ffb74d",
                  "Gấp 1\nkiểm tra", fs=8.7, weight="bold")
        else:
            _cell(ax, x0 + k * bw, y0, bw, h, "#bbdefb",
                  f"Gấp {k + 1}", fs=9.3)

    # Bracket under outer-train (folds 2..5), arrow to inner CV.
    xt0 = x0 + bw
    ax.plot([xt0, x1], [6.63, 6.63], color="#546e7a", lw=1.3)
    ax.plot([xt0, xt0], [6.56, 6.70], color="#546e7a", lw=1.3)
    ax.plot([x1, x1], [6.56, 6.70], color="#546e7a", lw=1.3)
    ax.text((xt0 + x1) / 2.0, 6.49, "tập huấn luyện ngoài (116 mẫu)",
            ha="center", va="top", fontsize=8.2, color=MUTED)
    _arrow(ax, (4.28, 6.32), (4.28, 6.09))

    ax.text(4.28, 5.98,
            "2. 5 gấp trong trên 116 mẫu ngoài-train (chọn siêu tham số C, γ).",
            ha="center", va="center", fontsize=10.2, color=INK)

    # Inner folds: 5 blocks over outer-train, inner fold 2 = validation.
    ix0, ix1 = xt0, x1
    iy0, ih = 5.25, 0.50
    ibw = (ix1 - ix0) / 5.0
    for k in range(5):
        if k == 1:
            _cell(ax, ix0 + k * ibw, iy0, ibw, ih, "#ffb74d",
                  f"Trong {k + 1}\nkiểm tra", fs=8.3, weight="bold")
        else:
            _cell(ax, ix0 + k * ibw, iy0, ibw, ih, "#a5d6a7",
                  f"Trong {k + 1}", fs=9.0)
    ax.text((ix0 + ix1) / 2.0, 5.09,
            "cam = kiểm tra; xanh dương = huấn luyện ngoài; xanh lá = huấn luyện trong",
            ha="center", va="top", fontsize=7.9, color=MUTED)

    _arrow(ax, (4.28, 5.02), (4.28, 4.48))
    _flow_box(
        ax, 0.52, 3.55, 6.78, 4.48,
        [
            "3. Huấn luyện lại trên toàn bộ 116 mẫu ngoài-train với (C, γ) đã chọn;",
            "chấm điểm trên 29 mẫu ngoài-validation.",
        ],
        fs=9.4,
    )
    _arrow(ax, (4.28, 3.55), (4.28, 2.98))
    _flow_box(
        ax, 0.52, 2.02, 6.78, 2.98,
        [
            "4. Lặp lại cho cả 5 gấp ngoài → mỗi mẫu được chấm điểm đúng 1 lần",
            "(145 điểm dự đoán ngoài, không rò rỉ dữ liệu giữa các gấp).",
        ],
        fs=9.4,
        fc="#f1f8e9",
        ec="#8bc34a",
    )

    # Preprocessing note.
    ax.add_patch(
        FancyBboxPatch(
            (0.52, 0.62), 6.26, 1.14,
            boxstyle="round,pad=0,rounding_size=0.07",
            facecolor="#fff8e1", edgecolor="#ffb300", linewidth=0.9, zorder=2,
        )
    )
    ax.text(
        0.68, 1.19,
        "Tiền xử lý dùng chung: chuẩn hoá → PCA 6 → góc [0, π].\n"
        "P2 (sạch): fit lại trên từng inner-train khi chọn và trên outer-train khi chấm điểm.\n"
        "P1 (đối chứng): fit một lần trên outer-train rồi dùng lại cho các gấp trong.",
        ha="left", va="center", fontsize=8.8, color=INK, linespacing=1.5, zorder=3,
    )

    # ---------------------------------------------------------------- Panel B
    ax.text(7.52, 7.88, "B. Blocked CV: khối hàng liền kề trong từng lớp",
            fontsize=14, fontweight="bold", color=INK, va="center")
    ax.text(7.52, 7.58,
            "Giữ nguyên thứ tự hàng gốc; không xáo trộn ngẫu nhiên.",
            fontsize=10.4, color=INK, va="center")

    cx0, cx1 = 8.45, 13.48
    gap = 0.07
    n_blocks = 4
    bw_b = (cx1 - cx0 - (n_blocks - 1) * gap) / n_blocks
    block_colors = ["#bbdefb", "#c8e6c9", "#ffe0b2", "#e1bee7"]
    row_ys = [6.15, 5.25]
    row_labels = ["Lớp 0", "Lớp 1"]
    for row_i, (ry, lab) in enumerate(zip(row_ys, row_labels)):
        ax.text(7.52, ry + 0.25, lab, ha="left", va="center",
                fontsize=10.6, color=INK, fontweight="bold")
        for b in range(n_blocks):
            bx = cx0 + b * (bw_b + gap)
            cell_w = bw_b / 3.0
            for c in range(3):
                _cell(ax, bx + c * cell_w, ry, cell_w, 0.50,
                      block_colors[b], ec="white", lw=1.2, z=2)
            ax.add_patch(
                Rectangle((bx, ry), bw_b, 0.50, facecolor="none",
                          edgecolor="#37474f", linewidth=0.9, zorder=4)
            )
            ax.text(bx + bw_b / 2.0, ry + 0.68, f"Gấp {b + 1}",
                    ha="center", va="center", fontsize=9.2, color=INK)

    # Bracket showing one contiguous block.
    bx_br = cx0
    ax.plot([bx_br, bx_br + bw_b], [5.13, 5.13], color="#546e7a", lw=1.3)
    ax.plot([bx_br, bx_br], [5.06, 5.20], color="#546e7a", lw=1.3)
    ax.plot([bx_br + bw_b, bx_br + bw_b], [5.06, 5.20], color="#546e7a", lw=1.3)
    ax.text(bx_br + bw_b / 2.0, 4.92,
            "1 khối = các hàng liền kề trong một lớp",
            ha="center", va="top", fontsize=8.4, color=MUTED)
    _arrow(ax, (bx_br + bw_b / 2.0, 4.64), (bx_br + bw_b / 2.0, 4.50))

    ax.add_patch(
        FancyBboxPatch(
            (7.52, 3.44), 6.0, 1.06,
            boxstyle="round,pad=0,rounding_size=0.07",
            facecolor="#eef4fb", edgecolor="#78909c", linewidth=1.0, zorder=2,
        )
    )
    ax.text(
        7.68, 3.97,
        "• Mỗi gấp nhận đúng một khối từ mỗi lớp (phân tầng theo lớp).\n"
        "• Khối cắt từ danh sách hàng gốc của từng lớp; offset = 0..4 xoay điểm\n"
        "   bắt đầu để kiểm tra độ nhạy của ranh giới khối.\n"
        "• K ∈ {4, 5, 6, 8} × offset ∈ {0, 1, 2, 3, 4} → 20 cấu hình.",
        ha="left", va="center", fontsize=8.9, color=INK, linespacing=1.45, zorder=3,
    )

    ax.add_patch(
        FancyBboxPatch(
            (7.52, 2.02), 6.0, 1.14,
            boxstyle="round,pad=0,rounding_size=0.07",
            facecolor="#f1f8e9", edgecolor="#8bc34a", linewidth=0.9, zorder=2,
        )
    )
    ax.text(
        7.68, 2.59,
        "Bên trong mỗi gấp ngoài vẫn dùng nested 5-fold (P2) để chọn siêu tham số;\n"
        "mô hình được huấn luyện lại trên toàn bộ outer-train rồi chấm trên khối kiểm tra.\n"
        "Với mô hình cố định (1-NN, đa số lớp): dùng cùng phép chia, không chọn tham số.",
        ha="left", va="center", fontsize=8.8, color=INK, linespacing=1.5, zorder=3,
    )

    ax.add_patch(
        FancyBboxPatch(
            (7.52, 0.62), 6.0, 1.14,
            boxstyle="round,pad=0,rounding_size=0.07",
            facecolor="#fff8e1", edgecolor="#ffb300", linewidth=0.9, zorder=2,
        )
    )
    ax.text(
        7.68, 1.19,
        "Vì sao dùng cả hai?\n"
        "• Nested + xáo trộn ngẫu nhiên: ước lượng chuẩn khi các hàng độc lập.\n"
        "• Blocked: mỗi khối hàng liền kề nằm trọn trong một gấp, nên đo mức sụt\n"
        "   hiệu năng khi cấu trúc thứ tự hàng bị chia ngẫu nhiên bỏ qua.",
        ha="left", va="center", fontsize=8.7, color=INK, linespacing=1.45, zorder=3,
    )

    _check_layout(fig, "fig_audit_nested_blocked")
    out = FIG_DIR / "fig_audit_nested_blocked.png"
    size = _save(fig, out)
    print(f"  schematic: {out.name} {size} dpi={DPI}")
    return out


# ------------------------------------------------- 5. positive control figure
def _pc_row(df: pd.DataFrame, target: str, mode: str, model: str) -> pd.Series:
    sel = df[(df["Target"] == target) & (df["Mode"] == mode)
             & (df["Model"] == model)]
    if len(sel) != 1:
        raise RuntimeError(f"Không tìm thấy đúng 1 dòng: {target}/{mode}/{model}")
    return sel.iloc[0]


def _delta_text(row_q: pd.Series) -> str:
    delta = float(row_q["Delta vs matched"])
    lo = float(row_q["CI low"])
    hi = float(row_q["CI high"])
    seeds = int(float(row_q["Seeds Q>RBF"]))
    return f"Δ={delta:+.2f} [{lo:+.2f}, {hi:+.2f}] ({seeds}/10)"


def _delta_color(lo: float, hi: float) -> str:
    if lo > 0:
        return "#1b5e20"
    if hi < 0:
        return "#b71c1c"
    return "#424242"


def _draw_pc_target(ax, df, target, title, ylim=(73.5, 101.0)):
    modes = ["Fixed prep", "P2 refit"]
    xt = [0, 1]
    rows_q = [_pc_row(df, target, m, "QSVM (C only)") for m in modes]
    rows_r = [_pc_row(df, target, m, "RBF matched (gamma=1.30, C only)")
              for m in modes]

    for i, m in enumerate(modes):
        q, r = rows_q[i], rows_r[i]
        qm, qs = float(q["Mean"]), float(q["SD"])
        rm, rs = float(r["Mean"]), float(r["SD"])
        ax.errorbar(
            i - 0.14, qm, yerr=qs, fmt="o", ms=9, capsize=5,
            color=Q_COLOR, ecolor=Q_COLOR, elinewidth=1.7,
            markeredgecolor="black", markeredgewidth=0.8, zorder=4,
        )
        ax.errorbar(
            i + 0.14, rm, yerr=rs, fmt="s", ms=8.5, capsize=5,
            color=R_COLOR, ecolor=R_COLOR, elinewidth=1.7,
            markeredgecolor="black", markeredgewidth=0.8, zorder=4,
        )
        ax.annotate(
            f"{qm:.2f}", (i - 0.14, qm + qs), xytext=(0, 5),
            textcoords="offset points", ha="center", va="bottom",
            fontsize=8.0, color=Q_COLOR, fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.8),
            zorder=6,
        )
        ax.annotate(
            f"{rm:.2f}", (i + 0.14, rm + rs), xytext=(0, 5),
            textcoords="offset points", ha="center", va="bottom",
            fontsize=8.0, color=R_COLOR, fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.8),
            zorder=6,
        )

    for i, q in enumerate(rows_q):
        txt = ("Fixed prep: " if i == 0 else "P2 refit: ") + _delta_text(q)
        col = _delta_color(float(q["CI low"]), float(q["CI high"]))
        ax.text(0.5, 0.985 if i == 0 else 0.935, txt, transform=ax.transAxes,
                ha="center", va="top", fontsize=7.6, color=col, zorder=6)

    ax.set_xlim(-0.55, 1.55)
    ax.set_ylim(*ylim)
    ax.set_xticks(xt)
    ax.set_xticklabels(["Fixed prep\n(cố định)", "P2 refit\n(fit lại)"], fontsize=8.8)
    ax.set_yticks([75, 80, 85, 90, 95])
    ax.set_title(title, fontsize=10.8, color=INK, pad=8)
    ax.grid(axis="y", color="#cfd8dc", alpha=0.55, lw=0.7)
    ax.set_axisbelow(True)


def fig_positive_control() -> Path:
    df = pd.read_csv(RESULTS_DIR / "positive_control_v2.csv")
    fig, axes = plt.subplots(2, 3, figsize=(13.6, 9.9))
    fig.subplots_adjust(left=0.065, right=0.985, top=0.855, bottom=0.105,
                        wspace=0.26, hspace=0.47)

    # (a) Oracle gate.
    ax = axes[0, 0]
    oracle_vals = pd.to_numeric(df["Oracle train acc"], errors="coerce").dropna()
    if len(oracle_vals) == 0 or not np.allclose(oracle_vals, 100.0):
        raise RuntimeError("Oracle không phải 100% ở mọi ô — kiểm tra lại CSV")
    for i, m in enumerate(["Fixed prep", "P2 refit"]):
        for off, col, fmt, ms in [(-0.14, Q_COLOR, "o", 9), (0.14, R_COLOR, "s", 8.5)]:
            ax.plot(i + off, 100.0, marker=fmt, ms=ms, color=col,
                    markeredgecolor="black", markeredgewidth=0.8, zorder=4,
                    linestyle="none")
    ax.axhline(95.0, color="#78909c", linestyle="--", linewidth=1.0, zorder=1)
    ax.text(-0.45, 91.5, "ngưỡng 95%", ha="left", va="top",
            fontsize=7.8, color="#546e7a")
    ax.text(0.5, 0.46, "14 mục tiêu × 4 mô hình\noracle = 100.0% (SD = 0)",
            transform=ax.transAxes, ha="center", va="center",
            fontsize=9.2, color=INK,
            bbox=dict(boxstyle="round,pad=0.35", fc="white", ec="#cfd8dc", lw=0.8))
    ax.set_xlim(-0.55, 1.55)
    ax.set_ylim(0, 112)
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["Fixed prep\n(cố định)", "P2 refit\n(fit lại)"], fontsize=8.8)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_ylabel("Độ chính xác (%)", fontsize=9.5)
    ax.set_title("(a) Oracle: train = test trên Gram sinh nhãn",
                 fontsize=10.8, color=INK, pad=8)
    ax.grid(axis="y", color="#cfd8dc", alpha=0.55, lw=0.7)
    ax.set_axisbelow(True)

    # (b,c) top-3 Q and R; (e,f) top-10 Q and R; (d) 145-dim reference.
    specs = [
        (axes[0, 1], "top3_Q", "(b) top-3, nhãn từ K_Q"),
        (axes[0, 2], "top3_R", "(c) top-3, nhãn từ K_RBF(1.30)"),
        (axes[1, 0], "y_Q (reference)", "(d) Tham chiếu 145 chiều (A)"),
        (axes[1, 1], "top10_Q", "(e) top-10, nhãn từ K_Q"),
        (axes[1, 2], "top10_R", "(f) top-10, nhãn từ K_RBF(1.30)"),
    ]
    for ax, target, title in specs:
        _draw_pc_target(ax, df, target, title)
        if ax not in (axes[0, 0], axes[1, 0]):
            ax.tick_params(labelleft=False)

    # Descriptive note for the 145-dim reference (A).
    axes[1, 0].text(
        0.5, 0.025,
        "A: Fixed CI chứa 0 (chưa xác nhận); P2 âm",
        transform=axes[1, 0].transAxes, ha="center", va="bottom",
        fontsize=7.8, color="#b71c1c",
        bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#ffcdd2", lw=0.7),
        zorder=6,
    )

    fig.suptitle(
        "Kiểm soát dương tính v2: oracle 100% và QSVM so với RBF khớp "
        "(10 phân vùng, seed 42..51)",
        fontsize=14.5, color=INK, y=0.975,
    )
    handles = [
        Line2D([0], [0], marker="o", linestyle="none", markersize=9,
               markerfacecolor=Q_COLOR, markeredgecolor="black",
               label="QSVM (C only)"),
        Line2D([0], [0], marker="s", linestyle="none", markersize=8.5,
               markerfacecolor=R_COLOR, markeredgecolor="black",
               label="RBF khớp (γ = 1.30, C only)"),
    ]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 0.942),
               ncol=2, frameon=False, fontsize=10.0)

    fig.text(
        0.5, 0.018,
        "Nguồn: results/positive_control_v2.csv. Điểm = trung bình 10 phân vùng; "
        "thanh lỗi = ±SD giữa các phân vùng. Δ = QSVM − RBF khớp (pp), "
        "CI 95% bootstrap ghép cặp 10.000 lần (chỉ nhiễu chia gấp).\n"
        "Oracle: SVC C=1e6 huấn luyện và chấm trên cùng Gram sinh nhãn (train = test). "
        "Chữ màu: xanh = CI hoàn toàn > 0; đỏ = CI hoàn toàn < 0; xám = CI chứa 0.",
        ha="center", va="bottom", fontsize=8.1, color="#37474f", linespacing=1.45,
    )

    _check_layout(fig, "fig_audit_positive_control")
    out = FIG_DIR / "fig_audit_positive_control.png"
    size = _save(fig, out)
    print(f"  positive control: {out.name} {size} dpi={DPI}")
    return out


# ------------------------------------------------------------ 6. ablation figure
def fig_ablation() -> Path:
    abl = pd.read_csv(RESULTS_DIR / "ablation_p2_deltas.csv")
    clean = pd.read_csv(RESULTS_DIR / "clean_protocol_results.csv").set_index("Model")
    p2 = pd.read_csv(RESULTS_DIR / "p2_6pc_ablation.csv").set_index("Model")

    full = _arr(clean.loc["Quantum (C only)", "Per-seed means"])
    rbf130 = _arr(clean.loc["RBF C only gamma=1.30", "Per-seed means"])
    ry_src = _arr(p2.loc["Quantum RY-only (C only)", "per-seed P2"])
    rbf025_src = _arr(p2.loc["RBF C only gamma=0.25", "per-seed P2"])

    def comp(name: str) -> np.ndarray:
        sel = abl.loc[abl["Comparison"] == name, "Per-seed delta (pp)"]
        if len(sel) != 1:
            raise RuntimeError(f"Thiếu so sánh {name!r} trong ablation_p2_deltas.csv")
        return _arr(sel.iloc[0])

    # Đối chiếu mảng per-seed dẫn xuất từ ablation_p2_deltas.csv với nguồn.
    if np.max(np.abs((full - comp("Full - RY-only")) - ry_src)) > 0.01:
        raise RuntimeError("RY-only per-seed không khớp nguồn")
    if np.max(np.abs((rbf130 - comp("RBF gamma 0.25 -> 1.30")) - rbf025_src)) > 0.01:
        raise RuntimeError("RBF 0.25 per-seed không khớp nguồn")

    series = [
        ("Full\n(RY + ZZ kề)", full, "#1565c0", "o"),
        ("Chỉ RY", ry_src, "#2e7d32", "^"),
        ("RBF\nγ = 0.25", rbf025_src, "#ef6c00", "s"),
        ("RBF\nγ = 1.30", rbf130, "#c62828", "D"),
    ]

    rng = np.random.default_rng(20261217)
    boot_idx = rng.integers(0, 10, size=(10_000, 10))
    stats = {}
    for label, arr, color, marker in series:
        arr = np.asarray(arr, dtype=float)
        boot = arr[boot_idx].mean(axis=1)
        stats[label] = {
            "mean": float(arr.mean()),
            "lo": float(np.percentile(boot, 2.5)),
            "hi": float(np.percentile(boot, 97.5)),
        }

    fig = plt.figure(figsize=(12.4, 5.9))
    ax = fig.add_axes([0.075, 0.20, 0.555, 0.69])
    side = fig.add_axes([0.665, 0.20, 0.315, 0.69])
    side.axis("off")

    for i, (label, arr, color, marker) in enumerate(series):
        arr = np.asarray(arr, dtype=float)
        jitter = rng.uniform(-0.11, 0.11, size=len(arr))
        ax.scatter(i + jitter, arr, s=18, color=color, alpha=0.42,
                   edgecolors="none", zorder=2)
        st = stats[label]
        ax.errorbar(
            i, st["mean"],
            yerr=[[st["mean"] - st["lo"]], [st["hi"] - st["mean"]]],
            fmt=marker, ms=10, capsize=6, color=color, ecolor=color,
            elinewidth=1.8, markeredgecolor="black", markeredgewidth=0.8,
            zorder=4, linestyle="none",
        )
        ax.annotate(
            f"{st['mean']:.2f} [{st['lo']:.2f}, {st['hi']:.2f}]",
            (i, st["hi"]), xytext=(0, 9), textcoords="offset points",
            ha="center", va="bottom", fontsize=8.0, color=INK,
            bbox=dict(boxstyle="round,pad=0.22", fc="white", ec="none", alpha=0.85),
            zorder=6,
        )

    ax.set_xlim(-0.55, 3.55)
    ax.set_ylim(67.0, 82.6)
    ax.set_xticks(np.arange(4))
    ax.set_xticklabels([s[0] for s in series], fontsize=9.8)
    ax.set_yticks(np.arange(68, 83, 2))
    ax.set_ylabel("Độ chính xác (%) — giao thức P2", fontsize=9.8)
    ax.grid(axis="y", color="#cfd8dc", alpha=0.55, lw=0.7)
    ax.set_axisbelow(True)
    ax.set_title(
        "Ablation dưới P2: Full, chỉ RY và hai bán kính RBF (10 phân vùng)",
        fontsize=13.2, color=INK, pad=12,
    )

    contrasts = [
        ("Full − chỉ RY", "Full - RY-only"),
        ("RBF 1.30 − RBF 0.25", "RBF gamma 0.25 -> 1.30"),
        ("Full − RBF 1.30", "Full - RBF gamma=1.30"),
        ("Chỉ RY − RBF 0.25", "RY-only - RBF gamma=0.25"),
    ]
    lines = ["Chênh lệch giữa các mô hình (pp) [CI 95%]", ""]
    for short, key in contrasts:
        row = abl.loc[abl["Comparison"] == key].iloc[0]
        d = float(row["Delta (pp)"])
        lo = float(row["CI low (pp)"])
        hi = float(row["CI high (pp)"])
        seeds = int(float(row["Seeds delta > 0"]))
        lines.append(f"{short}: {d:+.2f} [{lo:+.2f}, {hi:+.2f}] · {seeds}/10")
    lines += [
        "",
        "Số sau dấu · = số phân vùng có Δ > 0.",
        "",
        "CI 95%: bootstrap percentile 10.000 lần trên 10 phân vùng",
        "(seed 20261217); chỉ phản ánh nhiễu chia gấp, không phải",
        "khoảng tin cậy trích mẫu dữ liệu trên 145 mẫu.",
    ]
    side.text(
        0.0, 1.0, "\n".join(lines), transform=side.transAxes,
        ha="left", va="top", fontsize=8.6, color=INK, linespacing=1.55,
        bbox=dict(boxstyle="round,pad=0.65", fc="#f7f9fb", ec="#90a4ae", lw=1.0),
    )

    fig.text(
        0.5, 0.018,
        "Nguồn: results/ablation_p2_deltas.csv; mảng per-seed: "
        "results/clean_protocol_results.csv (Full, RBF 1.30) và "
        "results/p2_6pc_ablation.csv (chỉ RY, RBF 0.25).\n"
        "Điểm lớn = trung bình 10 phân vùng; thanh lỗi = CI 95% bootstrap "
        "percentile (10.000 lần, seed 20261217); chấm nhỏ = từng phân vùng. "
        "Giao thức P2: tiền xử lý fit lại mỗi inner-train.",
        ha="center", va="bottom", fontsize=8.0, color="#37474f", linespacing=1.45,
    )

    _check_layout(fig, "fig_audit_ablation")
    out = FIG_DIR / "fig_audit_ablation.png"
    size = _save(fig, out)
    print(f"  ablation: {out.name} {size} dpi={DPI}")
    return out


# ------------------------------------------------------------------------ main
def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    print("Tạo hình audit (300 dpi) vào", FIG_DIR)
    fig_nested_blocked()
    copy_png(RESULTS_DIR / "fig_selection_bias_grid.png",
             FIG_DIR / "fig_audit_grid_bias.png")
    copy_png(RESULTS_DIR / "fig_random_vs_blocked.png",
             FIG_DIR / "fig_audit_random_blocked.png")
    # Giữ một tệp CKA: dùng tên hiện có fig_cka_gamma.png, làm mới từ nguồn.
    copy_png(RESULTS_DIR / "fig_cka_gamma_labels.png",
             FIG_DIR / "fig_cka_gamma.png")
    fig_positive_control()
    fig_ablation()
    print("Xong.")


if __name__ == "__main__":
    main()
