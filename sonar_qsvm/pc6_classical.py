"""χ² và Laplacian trên 6-PC: tách 'họ kernel' khỏi 'số chiều'.

Bảng 4.9 cho thấy χ²/Laplacian trên 60-D đạt 80.90/84.97, cao hơn quantum
6-PC 76.76. Nhưng đó có thể là do **họ kernel** (χ²/L1 phù hợp dữ liệu không
âm) chứ không phải do 60 chiều. Module này chạy đúng hai kernel đó trên
6-PC (cùng không gian với quantum), 10 partition, nested (γ,C).

Nếu χ²/Laplacian 6-PC vẫn ~80–85%: khoảng cách là do họ kernel, không phải
số chiều. Nếu rơi xuống ~77%: 6-PC là một phần thật của khoảng cách.

Chạy:  python -m sonar_qsvm.pc6_classical
Xuất:  results/pc6_classical_results.csv
"""

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score
from sklearn.model_selection import StratifiedKFold
from sklearn.svm import SVC

from . import config, data
from .full_dim import KERNELS, chi2_kernel, laplacian_kernel
from .preprocessing import Preprocessor

SEEDS = list(range(config.RANDOM_STATE, config.RANDOM_STATE + 10))

# Lưới γ cho 6-PC. Không dùng lưới 60-D (γ=20–100) vì trên 6 chiều nó cho
# kernel xấp xỉ ma trận đơn vị; cũng không dùng lưới RBF 6-D vì χ²/L1 có
# thang khoảng cách khác.
GAMMAS = {
    "chi2": [0.1, 0.2, 0.5, 1.0, 2.0, 5.0],
    "laplacian": [0.02, 0.05, 0.1, 0.2, 0.5],
}
C_GRID = [1, 2, 5, 10]


def _nested(name, seed):
    fn = chi2_kernel if name == "chi2" else laplacian_kernel
    gammas = GAMMAS[name]
    outer = StratifiedKFold(config.N_SPLITS, shuffle=True, random_state=seed)
    inner = StratifiedKFold(config.INNER_SPLITS, shuffle=True,
                            random_state=config.INNER_SEED)
    X, y = data.load_raw()
    split = data.make_split(X, y)
    Xr, yr = split.X_train_raw, split.y_train
    scores = []
    for tr, va in outer.split(Xr, yr):
        p = Preprocessor().fit(Xr[tr])
        A, B = p.transform(Xr[tr]), p.transform(Xr[va])
        yt, yv = yr[tr], yr[va]
        best = (-1.0, None)
        for g in gammas:
            K = fn(A, A, g)
            for C in C_GRID:
                m = float(np.mean([
                    accuracy_score(yt[iv], SVC(kernel="precomputed", C=C).fit(
                        K[np.ix_(it, it)], yt[it]).predict(K[np.ix_(iv, it)]))
                    for it, iv in inner.split(K, yt)]))
                if m > best[0]:
                    best = (m, (g, C))
        g, C = best[1]
        scores.append(accuracy_score(
            yv, SVC(kernel="precomputed", C=C).fit(
                fn(A, A, g), yt).predict(fn(B, A, g))) * 100)
    return scores


def main():
    print(config.SEP)
    print("  χ² / LAPLACIAN TRÊN 6-PC — 10 partition, nested (γ,C)")
    print(config.SEP)
    rows = []
    for name, label in [("chi2", "χ² (6-PC)"), ("laplacian", "Laplacian (6-PC)")]:
        per_seed = []
        for seed in SEEDS:
            folds = _nested(name, seed)
            m = float(np.mean(folds))
            per_seed.append(m)
            print(f"  {label:22s} seed={seed}  {m:6.2f}", flush=True)
        rows.append({
            "Kernel": label,
            "Mean across seeds (%)": round(float(np.mean(per_seed)), 2),
            "SD across seeds (%)": round(float(np.std(per_seed)), 2),
            "Min (%)": round(float(np.min(per_seed)), 2),
            "Max (%)": round(float(np.max(per_seed)), 2),
            "Per-seed means": str([round(v, 2) for v in per_seed]),
        })
        print(f"  => {label:22s} {rows[-1]['Mean across seeds (%)']:.2f} "
              f"± {rows[-1]['SD across seeds (%)']:.2f}", flush=True)
    pd.DataFrame(rows).to_csv(
        config.RESULTS_DIR / "pc6_classical_results.csv", index=False)
    print(f"Xong. Kết quả ghi vào {config.RESULTS_DIR}")


if __name__ == "__main__":
    main()
