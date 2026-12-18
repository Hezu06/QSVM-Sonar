"""Tạo hình minh hoạ từ kết quả ĐÃ LƯU trong results/.

Nguyên tắc: script này không chạy lại thực nghiệm — nó chỉ đọc CSV/JSON.
Nhờ vậy hình luôn nhất quán với số liệu trong báo cáo, và có thể chạy
nhanh không cần PennyLane.

Chạy:  python -m sonar_qsvm.make_figures
Xuất:  figures_pkg/*.png
"""

import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from . import config


def fig_holdout():
    df = pd.read_csv(config.RESULTS_READ_DIR / "benchmark_holdout_results.csv")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.4))
    names = [m.replace(" SVM", "").replace("Quantum Kernel", "QSVM")
             for m in df["Model"]]
    colors = ["#90caf9", "#a5d6a7", "#ce93d8", "#ffcc80", "#ef9a9a"]

    ax1.barh(names, df["Accuracy (%)"], color=colors, edgecolor="black")
    ax1.set_xlim(60, 90)
    ax1.set_xlabel("Accuracy (%)")
    ax1.set_title("(a) Holdout accuracy — 63 mẫu")
    for i, v in enumerate(df["Accuracy (%)"]):
        ax1.text(v + 0.3, i, f"{v:.2f}", va="center", fontsize=9)

    cm_cols = ["True Rock", "Rock Predicted Mine", "Mine Predicted Rock", "True Mine"]
    if all(c in df.columns for c in cm_cols):
        x = np.arange(len(df))
        w = 0.2
        ax2.bar(x - 1.5*w, df["True Rock"], w, label="Rock đúng", color="#90caf9")
        ax2.bar(x - 0.5*w, df["Rock Predicted Mine"], w, label="Rock→Mine", color="#ef9a9a")
        ax2.bar(x + 0.5*w, df["Mine Predicted Rock"], w, label="Mine→Rock", color="#ffcc80")
        ax2.bar(x + 1.5*w, df["True Mine"], w, label="Mine đúng", color="#a5d6a7")
        ax2.set_xticks(x); ax2.set_xticklabels(names, rotation=20, ha="right", fontsize=8)
        ax2.set_ylabel("Số mẫu"); ax2.legend(fontsize=8)
        ax2.set_title("(b) Thành phần lỗi — holdout")
    plt.tight_layout()
    plt.savefig(config.RESULTS_DIR / "fig_holdout.png", dpi=200)
    plt.close()


def fig_cv():
    df = pd.read_csv(config.RESULTS_READ_DIR / "benchmark_cv_results.csv")
    fig, ax = plt.subplots(figsize=(7, 4.2))
    x = np.arange(len(df))
    ax.errorbar(x, df["Mean CV Accuracy (%)"], yerr=df["Std CV Accuracy (%)"],
                fmt="o", ms=8, capsize=5, color="#1565c0", ecolor="#555555",
                elinewidth=1.2, markeredgecolor="black", zorder=3)
    for i, v in enumerate(df["Mean CV Accuracy (%)"]):
        ax.annotate(f"{v:.2f}", (i, v), textcoords="offset points", xytext=(0, 12),
                    ha="center", fontsize=9)
    ax.set_xticks(x)
    ax.set_xticklabels([m.replace(" SVM", "").replace("Quantum Kernel", "QSVM")
                        for m in df["Model"]], rotation=15, ha="right", fontsize=9)
    ax.set_ylabel("CV accuracy (%)")
    ax.set_ylim(60, 85)
    ax.set_title("5-fold CV trên 145 mẫu huấn luyện (mean ± sd)")
    ax.grid(axis="y", alpha=0.4)
    plt.tight_layout()
    plt.savefig(config.RESULTS_DIR / "fig_cv.png", dpi=200)
    plt.close()


def fig_tuning_vs_nested():
    """Hình 'kể chuyện': flat-grid lạc quan thế nào so với nested."""
    try:
        sel = pd.read_csv(config.RESULTS_READ_DIR / "baseline_tuning_results.csv")
        nes = pd.read_csv(config.RESULTS_READ_DIR / "nested_cv_results.csv")
    except FileNotFoundError:
        print("  thiếu CSV tuning/nested — bỏ qua hình này")
        return
    fams = ["Linear", "Polynomial", "RBF", "Quantum"]
    flat = {r["Family"]: r["CV Mean (%)"] for _, r in sel.iterrows()}
    nest = {r["Model"]: r["Nested CV Mean (%)"] for _, r in nes.iterrows()}
    fig, ax = plt.subplots(figsize=(7, 4.2))
    x = np.arange(len(fams))
    for i, f in enumerate(fams):
        lo, hi = flat[f], nest[f]
        ax.plot([i - 0.13, i + 0.13], [lo, hi], color="#777777", lw=1.2, zorder=2)
        ax.scatter(i - 0.13, lo, s=55, color="#ffb74d", edgecolor="black",
                   zorder=3, label="Flat-grid CV (lạc quan)" if i == 0 else None)
        ax.scatter(i + 0.13, hi, s=55, color="#64b5f6", edgecolor="black",
                   zorder=3, label="Nested CV (ít lệch hơn)" if i == 0 else None)
        ax.annotate(f"{lo:.1f}", (i - 0.13, lo), textcoords="offset points",
                    xytext=(-8, 8), ha="right", fontsize=8.5)
        ax.annotate(f"{hi:.1f}", (i + 0.13, hi), textcoords="offset points",
                    xytext=(8, -12), ha="left", fontsize=8.5)
    ax.set_xticks(x); ax.set_xticklabels(fams)
    ax.set_xlim(-0.5, len(fams) - 0.35)
    ax.set_ylabel("CV accuracy (%)")
    ax.set_ylim(60, 92)
    ax.legend(fontsize=9, ncol=2, loc="upper center", frameon=False)
    ax.set_title("Thiên lệch chọn: cùng mô hình, hai cách chọn tham số")
    ax.grid(axis="y", alpha=0.4)
    plt.tight_layout()
    plt.savefig(config.RESULTS_DIR / "fig_selection_bias.png", dpi=200)
    plt.close()


def fig_noise():
    try:
        df = pd.read_csv(config.RESULTS_READ_DIR / "robustness_results.csv")
    except FileNotFoundError:
        print("  thiếu robustness_results.csv — bỏ qua hình này")
        return
    fig, ax = plt.subplots(figsize=(7, 4.2))
    x = df["Flip rate"] * 100
    ax.plot(x, df["QSVM (%)"], "o-", label="QSVM (C=1)", color="#e65100", lw=2)
    ax.plot(x, df["RBF tuned (%)"], "s--", label="RBF tuned (γ=2)", color="#1565c0", lw=2)
    ax.plot(x, df["RBF surrogate (%)"], "^:", label="RBF cùng bandwidth, C=1 (γ≈1.3)",
            color="#2e7d32", lw=2)
    # Đường C=10: cùng γ với surrogate nhưng cùng C với RBF tuned. Thiếu đường
    # này thì hình không cho thấy điều tiêu đề nói (đảo chiều ở C=10).
    if "RBF surrogate C=10 (%)" in df.columns:
        ax.plot(x, df["RBF surrogate C=10 (%)"], "D-.", color="#6d4c41", lw=2,
                label="RBF cùng bandwidth, C=10 (γ≈1.3)")
    ax.set_xlabel("Tỉ lệ nhãn huấn luyện bị lật (%)")
    ax.set_ylabel("Holdout accuracy (%)")
    ax.set_title("Chịu nhiễu nhãn — surrogate C=1 khớp, surrogate C=10 đảo chiều")
    ax.legend(); ax.grid(alpha=0.4)
    plt.tight_layout()
    plt.savefig(config.RESULTS_DIR / "fig_noise.png", dpi=200)
    plt.close()


def fig_ablation():
    try:
        df = pd.read_csv(config.RESULTS_READ_DIR / "circuit_ablation_results.csv")
    except FileNotFoundError:
        print("  thiếu circuit_ablation_results.csv — bỏ qua hình này")
        return
    fig, ax = plt.subplots(figsize=(7.4, 4.4))
    x = np.arange(len(df)); w = 0.26
    ax.bar(x - w, df["Holdout Accuracy (%)"], w, label="Holdout",
           color="#ffcc80", edgecolor="black")
    # Hai cơ sở CV: C = 1.0 cố định (cơ sở của bảng ablation) và C tune từng fold.
    ax.bar(x, df["CV Mean Acc (%, C=1.0 fixed)"], w, label="CV, C = 1.0",
           color="#90caf9", edgecolor="black",
           yerr=df["CV Std Acc (%, C=1.0 fixed)"], capsize=3)
    ax.bar(x + w, df["CV Mean Acc (%, C tuned)"], w, label="CV, C tuned",
           color="#a5d6a7", edgecolor="black",
           yerr=df["CV Std Acc (%, C tuned)"], capsize=3)
    ax.set_xticks(x)
    ax.set_xticklabels(["RY only", "Entangling only", "Full"], fontsize=9)
    ax.set_ylabel("Accuracy (%)")
    ax.set_ylim(0, 95)
    ax.legend(fontsize=9, ncol=3, loc="upper center", frameon=False)
    ax.set_title("Ablation: đóng góp của encoding và vướng víu")
    ax.grid(axis="y", alpha=0.4)
    plt.tight_layout()
    plt.savefig(config.RESULTS_DIR / "fig_ablation.png", dpi=200)
    plt.close()


def main():
    print(config.SEP)
    print("  TẠO HÌNH TỪ KẾT QUẢ ĐÃ LƯU (không chạy lại thực nghiệm)")
    print(config.SEP)
    fig_holdout(); print("  ✓ fig_holdout.png")
    fig_cv(); print("  ✓ fig_cv.png")
    fig_tuning_vs_nested(); print("  ✓ fig_selection_bias.png")
    fig_noise(); print("  ✓ fig_noise.png")
    fig_ablation(); print("  ✓ fig_ablation.png")
    print(f"\nXong. Hình ghi vào {config.RESULTS_DIR}")


if __name__ == "__main__":
    main()
