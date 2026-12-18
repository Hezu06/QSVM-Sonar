"""Repeated nested CV: 10 partition khác nhau của 145 mẫu train.

Vì sao cần module này. Mọi con số nested trong báo cáo trước đây đến từ **một**
lần chia 5 fold (seed 42). Với 145 mẫu, mỗi fold chỉ 29 mẫu, nên một lần chia
có thể lệch vài điểm. Module này lặp lại toàn bộ nested CV trên 10 partition
(seed 42..51), giữ nguyên holdout 63 mẫu, và báo mean ± sd **qua các partition**
— khác với sd trong một partition (độ lệch giữa 5 fold).

Protocol không đổi: mỗi outer fold fit lại StandardScaler/PCA/MinMax; inner
5-fold (seed 7) chọn hyperparameter; outer fold chỉ chấm điểm.

Chạy:  python -m sonar_qsvm.nested_repeats
Xuất:  results/nested_repeats_results.csv  (summary)
       results/nested_repeats_long.csv     (per seed)
"""

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score
from sklearn.model_selection import StratifiedKFold
from sklearn.svm import SVC

from . import config, data, evaluation
from .models import linear_grid, poly_grid, rbf_grid
from .preprocessing import Preprocessor, gamma_scale_of
from .quantum_kernel import (feature_map, feature_map_ring2, gram, states)

SEEDS = list(range(config.RANDOM_STATE, config.RANDOM_STATE + 10))


def _nested_quantum(circuit, X_raw, y, alphas, outer_seed):
    """Nested cho mạch: outer chấm điểm, inner chọn (alpha, C).

    Kernel của outer-train được tính một lần cho mỗi alpha rồi tái dùng cho
    mọi C; đây là cùng tối ưu với ``feature_maps._nested`` nhưng nhận seed.
    """
    outer = StratifiedKFold(config.N_SPLITS, shuffle=True,
                            random_state=outer_seed)
    inner = StratifiedKFold(config.INNER_SPLITS, shuffle=True,
                            random_state=config.INNER_SEED)
    scores, picks = [], []
    for tr, va in outer.split(X_raw, y):
        yt = y[tr]
        cache = {}
        best = (-1.0, None)
        for a in alphas:
            p = Preprocessor(alpha=a).fit(X_raw[tr])
            A = p.transform(X_raw[tr])
            S_A = states(A, circuit)
            K = gram(S_A)
            cache[a] = (p, A, S_A, K)
            for c in config.QUANTUM_C_GRID:
                accs = [accuracy_score(
                    yt[iv], SVC(kernel="precomputed", C=c).fit(
                        K[np.ix_(it, it)], yt[it]).predict(K[np.ix_(iv, it)]))
                    for it, iv in inner.split(K, yt)]
                m = float(np.mean(accs))
                if m > best[0]:
                    best = (m, (a, c))
        a, c = best[1]
        p, _, S_A, K = cache[a]
        B = p.transform(X_raw[va])
        scores.append(accuracy_score(
            y[va], SVC(kernel="precomputed", C=c).fit(K, yt).predict(
                gram(S_A, states(B, circuit)))) * 100)
        picks.append((a, c))
    return scores, picks


def _nested_rbf_fixed(X_raw, y, gamma, outer_seed):
    """Nested cho RBF với gamma CỐ ĐỊNH, chỉ tune C."""
    outer = StratifiedKFold(config.N_SPLITS, shuffle=True,
                            random_state=outer_seed)
    inner = StratifiedKFold(config.INNER_SPLITS, shuffle=True,
                            random_state=config.INNER_SEED)
    scores, picks = [], []
    for tr, va in outer.split(X_raw, y):
        p = Preprocessor().fit(X_raw[tr])
        A, B = p.transform(X_raw[tr]), p.transform(X_raw[va])
        yt = y[tr]
        inner_scores = {}
        for c in config.RBF_C_GRID:
            inner_scores[c] = float(np.mean([
                accuracy_score(yt[iv], SVC(kernel="rbf", C=c, gamma=gamma).fit(
                    A[it], yt[it]).predict(A[iv]))
                for it, iv in inner.split(A, yt)]))
        pick = max(inner_scores.items(), key=lambda kv: kv[1])[0]
        scores.append(accuracy_score(
            y[va], SVC(kernel="rbf", C=pick, gamma=gamma).fit(A, yt).predict(B)) * 100)
        picks.append(pick)
    return scores, picks


def _nested_sklearn(X_raw, y, grid, kernel, outer_seed):
    """Nested của evaluation.nested_cv — dùng cho RBF tuned / poly / linear."""
    return evaluation.nested_cv(
        X_raw, y, grid, False, kernel=kernel, seed=outer_seed)["folds"]


def main():
    print(config.SEP)
    print("  REPEATED NESTED CV — 10 partition của 145 mẫu train")
    print(config.SEP)

    X, y = data.load_raw()
    split = data.make_split(X, y)
    Xr, yr = split.X_train_raw, split.y_train
    p0 = Preprocessor().fit(Xr)
    gscale = gamma_scale_of(p0.transform(Xr))
    print(f"  gamma_scale = {gscale:.3f}; seeds = {SEEDS}")

    q_grid = [{"C": c} for c in config.QUANTUM_C_GRID]
    models = [
        ("Quantum (C only)",
         lambda s: evaluation.nested_cv(
             Xr, yr, q_grid, True, kernel="precomputed", seed=s)["folds"]),
        ("Quantum (alpha,C)",
         lambda s: _nested_quantum(
             feature_map, Xr, yr, config.ALPHA_MULTIPLIERS, s)[0]),
        ("Ring ZZ 2 reps (C only)",
         lambda s: _nested_quantum(feature_map_ring2, Xr, yr, [1.0], s)[0]),
        ("RBF tuned (C,gamma)",
         lambda s: _nested_sklearn(Xr, yr, rbf_grid(), "rbf", s)),
        ("RBF C only gamma=scale",
         lambda s: _nested_rbf_fixed(Xr, yr, gscale, s)[0]),
        ("RBF C only gamma=1.30",
         lambda s: _nested_rbf_fixed(Xr, yr, 1.30, s)[0]),
        ("RBF C only gamma=4.00",
         lambda s: _nested_rbf_fixed(Xr, yr, 4.00, s)[0]),
        ("RBF C only gamma=2.00",
         lambda s: _nested_rbf_fixed(Xr, yr, 2.00, s)[0]),
        ("Polynomial (d,C,gamma)",
         lambda s: _nested_sklearn(Xr, yr, poly_grid(), "poly", s)),
        ("Linear (C)",
         lambda s: _nested_sklearn(Xr, yr, linear_grid(), "linear", s)),
    ]

    rows, long = [], []
    for name, fn in models:
        per_seed = []
        for seed in SEEDS:
            folds = fn(seed)
            m = float(np.mean(folds))
            per_seed.append(m)
            long.append({
                "Model": name, "Seed": seed,
                "Nested CV Mean (%)": round(m, 2),
                "Nested CV SD within seed (%)": round(float(np.std(folds)), 2),
            })
            print(f"  {name:32s} seed={seed}  {m:6.2f}", flush=True)
        rows.append({
            "Model": name,
            "Mean across seeds (%)": round(float(np.mean(per_seed)), 2),
            "SD across seeds (%)": round(float(np.std(per_seed)), 2),
            "Min (%)": round(float(np.min(per_seed)), 2),
            "Max (%)": round(float(np.max(per_seed)), 2),
            "Per-seed means": str([round(v, 2) for v in per_seed]),
        })
        print(f"  => {name:32s} {rows[-1]['Mean across seeds (%)']:6.2f} "
              f"± {rows[-1]['SD across seeds (%)']:4.2f}  "
              f"[{rows[-1]['Min (%)']:.2f}, {rows[-1]['Max (%)']:.2f}]", flush=True)

    pd.DataFrame(rows).to_csv(
        config.RESULTS_DIR / "nested_repeats_results.csv", index=False)
    pd.DataFrame(long).to_csv(
        config.RESULTS_DIR / "nested_repeats_long.csv", index=False)
    print(f"\nXong. Kết quả ghi vào {config.RESULTS_DIR}")


if __name__ == "__main__":
    main()
