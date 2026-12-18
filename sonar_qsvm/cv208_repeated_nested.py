"""Repeated nested CV on all 208 samples — secondary sensitivity analysis.

THIS IS NOT A CLEAN TEST. The 63-sample holdout defined by
``data.make_split(seed=42)`` has already been observed and has informed the
analysis. The present experiment puts those samples back into outer-test folds,
so it cannot be reported as an unbiased holdout or used to replace Protocol A.
It is a robustness check: does the model ranking remain stable when the
evaluation uses all 208 samples instead of only the 145-sample training
partition?

Protocol. 10 partitions (seeds 42..51), outer stratified 5-fold, inner
stratified 5-fold (seed 7). For selection, StandardScaler -> PCA(6) -> MinMax is
refit on each inner-train (clean protocol, no preprocessing leak); for scoring
it is refit on the full outer-train. Hyperparameters are never selected using
outer-test labels. Models: Quantum C-only, RBF (C, gamma), RBF C-only
gamma=1.30, Polynomial (degree, C, gamma), Linear C.

Run:  python -m sonar_qsvm.cv208_repeated_nested
Out:  results/cv208_results.csv
"""

import time

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score
from sklearn.model_selection import StratifiedKFold
from sklearn.svm import SVC

from . import config, data
from .inner_refit_sensitivity import (_inner_folds, _score_quantum,
                                      _score_sklearn, _select_quantum,
                                      _select_sklearn)
from .models import linear_grid, poly_grid, rbf_grid
from .preprocessing import Preprocessor

SEEDS = list(range(config.RANDOM_STATE, config.RANDOM_STATE + 10))

LABEL = ("Secondary sensitivity analysis: the 63 holdout has already been "
         "observed, so this is not a clean test; do not replace Protocol A.")


def _select_rbf_fixed(X_raw, y, gamma, c_grid=None):
    """Select C by inner CV with gamma held fixed, preprocessing refit inside."""
    c_grid = config.RBF_C_GRID if c_grid is None else c_grid
    scores = np.zeros(len(c_grid))
    for itr, iva in _inner_folds(y):
        prep = Preprocessor().fit(X_raw[itr])
        A = prep.transform(X_raw[itr])
        B = prep.transform(X_raw[iva])
        for j, c in enumerate(c_grid):
            pred = SVC(kernel="rbf", C=c, gamma=gamma).fit(
                A, y[itr]).predict(B)
            scores[j] += accuracy_score(y[iva], pred)
    return {"C": float(c_grid[int(np.argmax(scores))]), "gamma": gamma}


def _models():
    """(name, select, score) with the same selection/scoring as the main
    clean protocol (inner_refit_sensitivity)."""
    return [
        ("Quantum (C only)",
         lambda X_raw, y: {"C": _select_quantum(
             X_raw, y, config.QUANTUM_C_GRID)},
         lambda X_raw, y, tr, va, p: _score_quantum(
             X_raw, y, tr, va, p["C"])),
        ("RBF tuned (C,gamma)",
         lambda X_raw, y: _select_sklearn(X_raw, y, rbf_grid(), "rbf"),
         lambda X_raw, y, tr, va, p: _score_sklearn(
             X_raw, y, tr, va, p, "rbf")),
        ("RBF C only gamma=1.30",
         lambda X_raw, y: _select_rbf_fixed(X_raw, y, 1.30),
         lambda X_raw, y, tr, va, p: _score_sklearn(
             X_raw, y, tr, va, p, "rbf")),
        ("Polynomial (d,C,gamma)",
         lambda X_raw, y: _select_sklearn(X_raw, y, poly_grid(), "poly"),
         lambda X_raw, y, tr, va, p: _score_sklearn(
             X_raw, y, tr, va, p, "poly")),
        ("Linear (C)",
         lambda X_raw, y: _select_sklearn(X_raw, y, linear_grid(), "linear"),
         lambda X_raw, y, tr, va, p: _score_sklearn(
             X_raw, y, tr, va, p, "linear")),
    ]


def _reference_means():
    """Existing 145-train results, for the ranking comparison in the console."""
    out = {}
    for fname, col in [
        ("inner_refit_sensitivity.csv", "Mean across seeds (%)"),
        ("nested_repeats_results.csv", "Mean across seeds (%)"),
    ]:
        path = config.RESULTS_DIR / fname
        if path.exists():
            df = pd.read_csv(path)
            out[fname] = dict(zip(df["Model"], df[col]))
    return out


def main():
    t_start = time.perf_counter()
    print(config.SEP)
    print("  REPEATED NESTED CV — ALL 208 SAMPLES")
    print("  *** SECONDARY SENSITIVITY ANALYSIS, NOT A CLEAN TEST ***")
    print("  The 63-sample holdout has already been observed. Numbers below")
    print("  are a robustness check of the ranking, not a new clean test.")
    print(config.SEP)

    X, y = data.load_raw()
    print(f"  {len(y)} samples ({int((y == 1).sum())} M / "
          f"{int((y == -1).sum())} R); outer {config.N_SPLITS}-fold, "
          f"inner {config.INNER_SPLITS}-fold (seed {config.INNER_SEED})")
    print(f"  partitions: seeds {SEEDS[0]}..{SEEDS[-1]} ({len(SEEDS)})")
    print(f"  models: {[m[0] for m in _models()]}")
    print("  selection: preprocessing refit on each inner-train; scoring: "
          "preprocessing refit on outer-train\n")

    rows, long_rows = [], []
    timings = {}
    for name, select, score in _models():
        t_model = time.perf_counter()
        per_seed, within_sd, all_picks = [], [], []
        for seed in SEEDS:
            outer = StratifiedKFold(config.N_SPLITS, shuffle=True,
                                    random_state=seed)
            folds, picks = [], []
            for tr, va in outer.split(X, y):
                best = select(X[tr], y[tr])
                folds.append(score(X, y, tr, va, best))
                picks.append(best)
            m = float(np.mean(folds))
            per_seed.append(m)
            within_sd.append(float(np.std(folds)))
            all_picks.append(picks)
            long_rows.append({
                "Model": name, "Seed": seed,
                "Mean (%)": round(m, 2),
                "SD within partition (%)": round(float(np.std(folds)), 2),
                "Per-fold (%)": str([round(f, 2) for f in folds]),
                "Picks": str(picks),
            })
            print(f"  {name:26s} seed={seed}  {m:6.2f}  "
                  f"folds={[round(f, 2) for f in folds]}", flush=True)
        mean = float(np.mean(per_seed))
        sd = float(np.std(per_seed))
        rows.append({
            "Model": name,
            **{f"Seed {s} (%)": round(v, 2)
               for s, v in zip(SEEDS, per_seed)},
            "Mean (%)": round(mean, 2),
            "SD across partitions (%)": round(sd, 2),
            "Min (%)": round(float(np.min(per_seed)), 2),
            "Max (%)": round(float(np.max(per_seed)), 2),
            "Mean within-partition SD (%)": round(float(np.mean(within_sd)), 2),
            "Label": LABEL,
        })
        timings[name] = time.perf_counter() - t_model
        # Incremental write so a long run leaves usable artifacts.
        pd.DataFrame(rows).to_csv(
            config.RESULTS_DIR / "cv208_results.csv", index=False)
        print(f"  => {name:26s} {mean:6.2f} ± {sd:4.2f}  "
              f"[{np.min(per_seed):.2f}, {np.max(per_seed):.2f}]  "
              f"({timings[name]:.1f} s)\n", flush=True)

    # Ranking by mean across partitions (1 = best).
    order = sorted(rows, key=lambda r: -r["Mean (%)"])
    rank = {r["Model"]: i + 1 for i, r in enumerate(order)}
    for r in rows:
        r["Rank (by mean)"] = rank[r["Model"]]
    cols = ["Model", *[f"Seed {s} (%)" for s in SEEDS], "Mean (%)",
            "SD across partitions (%)", "Min (%)", "Max (%)",
            "Mean within-partition SD (%)", "Rank (by mean)", "Label"]
    out = pd.DataFrame(rows)[cols]
    out.to_csv(config.RESULTS_DIR / "cv208_results.csv", index=False)

    # ------------------------------------------------------ ranking comparison
    print(config.SEP)
    print("  RANKING — 208 samples vs existing 145-train results")
    print(config.SEP)
    refs = _reference_means()
    header = f"  {'Model':26s} {'208 mean':>9s} {'±SD':>5s} {'rank':>4s}"
    for fname in refs:
        header += f"  {fname.replace('_results.csv','').replace('_',' ')[:18]:>18s}"
    print(header)
    for r in order:
        line = (f"  {r['Model']:26s} {r['Mean (%)']:9.2f} "
                f"{r['SD across partitions (%)']:5.2f} {r['Rank (by mean)']:4d}")
        for fname, means in refs.items():
            v = means.get(r["Model"])
            line += f"  {v:18.2f}" if v is not None else f"  {'-':>18s}"
        print(line)

    print(config.SEP)
    print("  RUNTIME")
    print(config.SEP)
    for name, sec in timings.items():
        print(f"  {name:26s} {sec:8.1f} s")
    total = time.perf_counter() - t_start
    print(f"  {'TOTAL':26s} {total:8.1f} s")
    print("\n  Nhắc lại: đây là phân tích độ nhạy thứ cấp, KHÔNG phải test sạch;")
    print("  holdout 63 mẫu đã được quan sát. Không thay thế Protocol A.")
    print(f"\nXong. Kết quả ghi vào {config.RESULTS_DIR}")


if __name__ == "__main__":
    main()
