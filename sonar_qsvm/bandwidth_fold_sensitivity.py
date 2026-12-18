"""Sensitivity analysis: select matched-RBF bandwidth inside outer-train folds.

Motivation
----------
The main clean protocol uses a fixed matched RBF gamma = 1.30 chosen by CKA-opt
on all 145 training samples.  That choice uses no labels, but it does use the
feature distribution of all 145 samples, including the samples that serve as
outer-test in individual CV partitions.  This module checks whether the main
result is robust to selecting the bandwidth without seeing the outer-test.

For every one of the 5 outer folds x 10 partitions (seeds 42..51):
  1. Fit Preprocessor on outer-train only.
  2. Build the quantum Gram matrix and an RBF Gram grid on outer-train only.
  3. Pick gamma* maximizing CKA(quantum Gram, RBF Gram) on outer-train only.
  4. Tune C for RBF with that gamma* by the same inner 5-fold refit-inner
     protocol used in clean_protocol; score on outer-test.
  5. Also score fixed-gamma RBF controls on the same outer folds, and the
     Quantum C-only reference, so all paired differences use identical splits.

Outputs
-------
results/bandwidth_fold_sensitivity.csv   per-fold rows (Seed, Fold, Model, ...)
results/bandwidth_fold_summary.csv       mean ± SD, gamma* distribution
results/bandwidth_sensitivity_grid.csv   fixed-gamma summary
results/bandwidth_fold_inference.csv     corrected resampled t comparisons

Run:
    python -m sonar_qsvm.bandwidth_fold_sensitivity
"""
import time

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.model_selection import StratifiedKFold

from . import config, data
from .clean_protocol import (
    SEEDS,
    _select_quantum,
    _select_sklearn,
    _score_quantum,
    _score_sklearn,
    _states,
    MATCHED_GAMMA,
)
from .preprocessing import Preprocessor
from .quantum_kernel import feature_map, gram

# Same grid as bandwidth.py (which produced CKA-opt gamma 1.309 on all 145).
GAMMA_GRID = np.geomspace(0.02, 20.0, 300)
FIXED_GAMMAS = [0.80, 1.00, 1.30, 1.60, 2.00]
N_SPLITS = config.N_SPLITS
N_TEST = 29
N_TRAIN = 145 - N_TEST

OUT_FOLDS = config.RESULTS_DIR / "bandwidth_fold_sensitivity.csv"
OUT_SUMMARY = config.RESULTS_DIR / "bandwidth_fold_summary.csv"
OUT_GRID = config.RESULTS_DIR / "bandwidth_sensitivity_grid.csv"
OUT_INFER = config.RESULTS_DIR / "bandwidth_fold_inference.csv"


def _cka_centered(Qc, norm_q, K):
    """CKA between centered quantum Gram Qc and raw kernel K."""
    n = K.shape[0]
    Kc = K - K.mean(axis=0, keepdims=True) - K.mean(axis=1, keepdims=True) + K.mean()
    den = norm_q * np.sqrt(np.sum(Kc * Kc))
    return float(np.sum(Qc * Kc) / den) if den > 1e-15 else 0.0


def select_gamma_cka(Kq, A, gamma_grid=GAMMA_GRID):
    """Return (gamma*, max CKA) using outer-train Gram and features only."""
    from sklearn.metrics.pairwise import rbf_kernel

    n = len(Kq)
    H = np.eye(n) - np.ones((n, n)) / n
    Qc = H @ Kq @ H
    norm_q = np.sqrt(np.sum(Qc * Qc))
    best_g, best_c = None, -2.0
    for g in gamma_grid:
        c = _cka_centered(Qc, norm_q, rbf_kernel(A, gamma=float(g)))
        if c > best_c:
            best_g, best_c = float(g), float(c)
    return best_g, best_c


def _corrected_t(diffs, k=N_SPLITS, r=len(SEEDS), n_test=N_TEST, n_train=N_TRAIN):
    diffs = np.asarray(diffs, dtype=float)
    mean_d = float(diffs.mean())
    sd_d = float(diffs.std(ddof=1))
    factor = 1.0 / (k * r) + n_test / n_train
    se = float(np.sqrt(factor * np.var(diffs, ddof=1)))
    df_t = k * r - 1
    t = mean_d / se if se > 1e-12 else (0.0 if abs(mean_d) < 1e-12 else np.inf)
    p = float(2 * stats.t.sf(abs(t), df_t)) if np.isfinite(t) else 0.0
    return mean_d, sd_d, se, t, df_t, p, factor


def run(seeds=SEEDS):
    X, y = data.load_raw()
    split = data.make_split(X, y)
    Xr, yr = split.X_train_raw, split.y_train
    rows = []
    t0 = time.perf_counter()
    for seed in seeds:
        outer = StratifiedKFold(N_SPLITS, shuffle=True, random_state=seed)
        for fold, (tr, va) in enumerate(outer.split(Xr, yr)):
            if len(va) != N_TEST or len(tr) != N_TRAIN:
                raise RuntimeError(f"unexpected split sizes: {len(tr)}/{len(va)}")
            # Quantum C-only reference on the same outer fold.
            best_q, inner_q = _select_quantum(
                Xr[tr], yr[tr], config.QUANTUM_C_GRID, feature_map)
            acc_q, _ = _score_quantum(Xr, yr, tr, va, best_q, feature_map)
            rows.append({
                "Seed": int(seed), "Fold": int(fold),
                "Model": "Quantum (C only)", "Gamma": np.nan,
                "Best CKA": np.nan, "Selected": str(best_q),
                "Outer accuracy (%)": round(float(acc_q), 4),
                "Inner val mean (%)": round(float(inner_q) * 100, 4),
            })

            # Per-fold matched RBF: gamma* from outer-train CKA only.
            prep = Preprocessor().fit(Xr[tr])
            A = prep.transform(Xr[tr])
            Kq = gram(_states(A))
            gamma_star, cka_star = select_gamma_cka(Kq, A)
            grid = [{"C": float(c), "gamma": float(gamma_star)}
                    for c in config.RBF_C_GRID]
            best_m, inner_m = _select_sklearn(Xr[tr], yr[tr], grid, "rbf")
            acc_m, _ = _score_sklearn(Xr, yr, tr, va, best_m, "rbf")
            rows.append({
                "Seed": int(seed), "Fold": int(fold),
                "Model": "RBF matched per-fold", "Gamma": round(gamma_star, 6),
                "Best CKA": round(cka_star, 6), "Selected": str(best_m),
                "Outer accuracy (%)": round(float(acc_m), 4),
                "Inner val mean (%)": round(float(inner_m) * 100, 4),
            })

            # Fixed-gamma RBF controls on identical outer folds.
            for g in FIXED_GAMMAS:
                c = float(g)
                grid_g = [{"C": float(c2), "gamma": c} for c2 in config.RBF_C_GRID]
                best_g, inner_g = _select_sklearn(Xr[tr], yr[tr], grid_g, "rbf")
                acc_g, _ = _score_sklearn(Xr, yr, tr, va, best_g, "rbf")
                rows.append({
                    "Seed": int(seed), "Fold": int(fold),
                    "Model": f"RBF fixed gamma={c:.2f}", "Gamma": c,
                    "Best CKA": np.nan, "Selected": str(best_g),
                    "Outer accuracy (%)": round(float(acc_g), 4),
                    "Inner val mean (%)": round(float(inner_g) * 100, 4),
                })
            print(f"seed={seed} fold={fold}  Q={acc_q:.2f}  "
                  f"matched(fold)={acc_m:.2f} (γ*={gamma_star:.3f}, CKA={cka_star:.3f})",
                  flush=True)

    df = pd.DataFrame(rows)
    df.to_csv(OUT_FOLDS, index=False)

    # Model summaries over the SAME 50 outer folds.
    summary_rows = []
    for model, sub in df.groupby("Model", sort=False):
        per_seed = sub.groupby("Seed")["Outer accuracy (%)"].mean()
        g = sub["Gamma"].dropna()
        summary_rows.append({
            "Model": model,
            "Mean across seeds (%)": round(float(per_seed.mean()), 4),
            "SD across seeds (%)": round(float(per_seed.std(ddof=0)), 4),
            "Min (%)": round(float(per_seed.min()), 4),
            "Max (%)": round(float(per_seed.max()), 4),
            "Gamma* mean": round(float(g.mean()), 4) if len(g) else np.nan,
            "Gamma* SD": round(float(g.std(ddof=0)), 4) if len(g) else np.nan,
            "Gamma* min": round(float(g.min()), 4) if len(g) else np.nan,
            "Gamma* max": round(float(g.max()), 4) if len(g) else np.nan,
            "Best CKA mean": round(float(sub["Best CKA"].mean()), 4) if model == "RBF matched per-fold" else np.nan,
        })
    summ = pd.DataFrame(summary_rows)
    summ.to_csv(OUT_SUMMARY, index=False)
    grid = summ[summ["Model"].str.startswith("RBF fixed gamma=")]
    grid.to_csv(OUT_GRID, index=False)

    # Paired fold diffs and corrected resampled t (same formula as H6).
    
    wide = df.pivot_table(index=["Seed", "Fold"], columns="Model",
                          values="Outer accuracy (%)")
    comparisons = [
        ("Quantum (C only)", "RBF matched per-fold",
         "Quantum vs per-fold matched RBF"),
        ("Quantum (C only)", "RBF fixed gamma=1.30",
         "Quantum vs fixed RBF γ=1.30"),
        ("RBF matched per-fold", "RBF fixed gamma=1.30",
         "Per-fold matched vs fixed RBF γ=1.30"),
    ]
    for g in FIXED_GAMMAS:
        if abs(g - MATCHED_GAMMA) > 1e-9:
            comparisons.append(("Quantum (C only)", f"RBF fixed gamma={g:.2f}",
                                f"Quantum vs fixed RBF γ={g:.2f}"))
    inf_rows = []
    for a, b, label in comparisons:
        diffs = (wide[a] - wide[b]).values
        md, sd, se, t, df_t, p, factor = _corrected_t(diffs)
        inf_rows.append({
            "Comparison": label, "Model A": a, "Model B": b,
            "Mean diff (pp)": round(md, 4),
            "SD fold diffs (pp)": round(sd, 4),
            "Corrected SE (pp)": round(se, 4),
            "t": round(float(t), 4) if np.isfinite(t) else "inf",
            "df": df_t, "p corrected-t": round(p, 6),
            "k folds": N_SPLITS, "r repeats": len(seeds),
            "n_test": N_TEST, "n_train": N_TRAIN,
            "Correction factor": round(factor, 6),
            "Note": ("Exploratory sensitivity comparison; corrected resampled "
                     "t (Nadeau & Bengio 2003 / Bouckaert & Frank 2004); "
                     "paired fold diffs over identical outer folds."),
        })
    inf = pd.DataFrame(inf_rows)
    inf.to_csv(OUT_INFER, index=False)
    print(f"runtime {time.perf_counter() - t0:.1f}s")
    print(f"-> {OUT_FOLDS}")
    print(f"-> {OUT_SUMMARY}")
    print(f"-> {OUT_GRID}")
    print(f"-> {OUT_INFER}")
    return df, summ, inf


if __name__ == "__main__":
    run()
