"""Blocked K=5 CV for the dimension sweep (review follow-up, 2026-12-19).

``pca_dim_sweep`` shows that, under random CV, classical kernels profit from the
60 raw features (Laplacian 75.93 -> 84.48) while the quantum kernel does not
profit from 10 or 15 components.  This module asks whether that 60-D advantage
survives blocked CV, i.e. when the validation fold is a contiguous block of the
file order (proxy for aspect angle) instead of a random sample.

Protocol (identical to ``blocked_k5`` / ``blocked_inner_cv`` variant R):
  * outer folds: ``blocked_repeated.blocked_folds`` with K=5, offsets 0-4;
  * hyper-parameters chosen on the outer-train only, by an inner stratified
    5-fold (seed 7), preprocessing refit on every inner split (variant R);
  * variant A2 repeats the selection with leave-one-block-out inner folds
    (``blocked_inner_cv.inner_folds``) as a robustness check;
  * models and grids are those of ``pca_dim_sweep``: RBF tuned (C, gamma),
    Linear (C) and Laplacian (gamma, C), each at d = 6 (PCA-6) and d = 60
    (no PCA).

Validation: fold structure, prediction completeness, and reproduction of the
variant-R d=6 rows of ``blocked_k5_results.csv`` (RBF tuned, Linear).

Run:   python -m sonar_qsvm.blocked_dim_sweep
Out:   results/blocked_dim_sweep_results.csv
       results/blocked_dim_sweep_predictions.csv
       results/blocked_dim_sweep_picks.csv
       results/blocked_dim_sweep_inference.csv
"""

import time

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score

from . import config, data
from .blocked_inner_cv import K, OFFSETS, corrected_t, inner_folds
from .blocked_repeated import _original_train_order, _validate_folds, blocked_folds
from .pca_dim_sweep import (FULL_DIM, LAPLACIAN, LINEAR, RBF, _fit_context,
                            _fmt_params, _matrices, _param_key, _predict,
                            _score_outer, _select, model_specs)

R = config.RESULTS_DIR
VARIANTS = ("R", "A2")
JOBS = [(RBF, 6), (RBF, FULL_DIM), (LINEAR, 6), (LINEAR, FULL_DIM),
        (LAPLACIAN, 6), (LAPLACIAN, FULL_DIM)]
PRED_COLS = ["Variant", "Model", "d", "Offset", "Fold", "Sample index",
             "y_true", "y_pred", "Correct"]
PICK_COLS = ["Variant", "Model", "d", "Offset", "Fold", "Selected",
             "Inner val mean (%)", "Outer fold acc (%)"]


def _select_folds(kind, kernel, grid, d, X_raw, y, folds):
    """``pca_dim_sweep._select`` with caller-supplied inner folds."""
    keys = sorted({_param_key(kind, p) for p in grid})
    scores = np.zeros(len(grid))
    for itr, iva in folds:
        ctx = _fit_context(kind, d, X_raw[itr])
        mats = {key: _matrices(kind, ctx, X_raw[iva], key) for key in keys}
        for j, params in enumerate(grid):
            fit_mat, val_mat = mats[_param_key(kind, params)]
            pred = _predict(kind, kernel, fit_mat, val_mat, params, y[itr])
            scores[j] += accuracy_score(y[iva], pred)
    best = int(np.argmax(scores))
    return dict(grid[best]), float(scores[best] / len(folds))


def run():
    t_all = time.perf_counter()
    X, y = data.load_raw()
    split = data.make_split(X, y)
    Xr, yr = split.X_train_raw, split.y_train
    orig = _original_train_order(X, y, split)
    print(config.SEP)
    print("  BLOCKED K=5 CV CHO QUÉT SỐ CHIỀU (d = 6 và 60)")
    print(config.SEP)
    specs = model_specs()
    rows, picks, preds = [], [], []
    for variant in VARIANTS:
        for name, d in JOBS:
            spec = specs[name]
            kind, kernel, grid = spec["kind"], spec["kernel"], spec["grid"](d)
            t0 = time.perf_counter()
            fold_acc = {}
            for offset in OFFSETS:
                folds = blocked_folds(yr, orig, K, offset)
                _validate_folds(folds, yr, f"{variant}: {name} d={d} offset={offset}")
                for k, (tr, va) in enumerate(folds):
                    inner = inner_folds(variant, tr, yr, orig, offset, k)
                    assert not any(np.intersect1d(a, b).size for a, b in inner)
                    assert all(np.isin(a, tr).all() and np.isin(b, tr).all()
                               for a, b in inner)
                    if variant == "R":
                        best, inner_best = _select(kind, kernel, grid, d, Xr[tr], yr[tr])
                    else:
                        best, inner_best = _select_folds(kind, kernel, grid, d, Xr, yr, inner)
                    acc, pred = _score_outer(kind, kernel, d, Xr, yr, tr, va, best)
                    fold_acc[(offset, k)] = acc
                    picks.append({"Variant": variant, "Model": name, "d": int(d),
                                  "Offset": offset, "Fold": k,
                                  "Selected": _fmt_params(kind, best),
                                  "Inner val mean (%)": round(inner_best * 100, 4),
                                  "Outer fold acc (%)": round(acc, 4)})
                    for i, idx in enumerate(va):
                        preds.append({"Variant": variant, "Model": name, "d": int(d),
                                      "Offset": offset, "Fold": k,
                                      "Sample index": int(idx),
                                      "y_true": int(yr[idx]), "y_pred": int(pred[i]),
                                      "Correct": int(yr[idx] == pred[i])})
            vals = np.array(list(fold_acc.values()))
            per_offset = [np.mean([fold_acc[(o, k)] for k in range(K)]) for o in OFFSETS]
            rows.append({"Variant": variant, "Model": name, "d": int(d), "N folds": len(vals),
                         "Mean (%)": round(float(vals.mean()), 4),
                         "SD (%)": round(float(vals.std(ddof=1)), 4),
                         "Min (%)": round(float(vals.min()), 4),
                         "Max (%)": round(float(vals.max()), 4),
                         "Per-offset means (%)": [round(float(v), 4) for v in per_offset],
                         "Runtime (s)": round(time.perf_counter() - t0, 1)})
            print(f"  {variant:3s} {name:22s} d={d:<2d} {vals.mean():6.2f} +/- "
                  f"{vals.std(ddof=1):5.2f}  per offset={[round(v, 2) for v in per_offset]}"
                  f"  ({time.perf_counter() - t0:.1f}s)", flush=True)

    pred_df = pd.DataFrame(preds, columns=PRED_COLS).sort_values(
        ["Variant", "Model", "d", "Offset", "Fold", "Sample index"]).reset_index(drop=True)
    pick_df = pd.DataFrame(picks, columns=PICK_COLS).sort_values(
        ["Variant", "Model", "d", "Offset", "Fold"]).reset_index(drop=True)
    res_df = pd.DataFrame(rows)

    # ------------------------------------------------------------ validation
    print("\n  VALIDATION")
    n = len(yr)
    for (v, m, d, o), g in pred_df.groupby(["Variant", "Model", "d", "Offset"]):
        idx = np.sort(g["Sample index"].values)
        if len(idx) != n or not np.array_equal(idx, np.arange(n)):
            raise RuntimeError(f"prediction completeness failed at {(v, m, d, o)}")
    print("  OK predictions: each sample exactly once per (variant, model, d, offset).")
    recomputed = (pred_df.groupby(["Variant", "Model", "d", "Offset", "Fold"])["Correct"]
                  .mean() * 100)
    worst = 0.0
    for r in pick_df.to_dict("records"):
        ref = float(recomputed[(r["Variant"], r["Model"], r["d"], r["Offset"], r["Fold"])])
        worst = max(worst, abs(r["Outer fold acc (%)"] - ref))
    if worst > 5e-5 + 1e-9:
        raise RuntimeError(f"pick rows disagree with predictions: {worst}")
    print(f"  OK picks: fold accuracies equal those recomputed from predictions "
          f"(max |diff| {worst:.1e}).")
    old = pd.read_csv(R / "blocked_k5_results.csv").set_index("Model")
    for name in (RBF, LINEAR):
        got = float(res_df[(res_df["Variant"] == "R") & (res_df["Model"] == name)
                           & (res_df["d"] == 6)]["Mean (%)"].iloc[0])
        ref = float(old.loc[name, "Blocked K=5 mean (%)"])
        ok = abs(got - ref) <= 0.01
        print(f"  [{'PASS' if ok else 'FAIL'}] reproduction {name} d=6 (variant R): "
              f"{got:.4f} vs blocked_k5_results.csv {ref:.2f}")
        if not ok:
            raise RuntimeError(f"reproduction failed for {name} d=6")

    # ------------------------------------------------------------- inference
    def acc_of(variant, model, d, offset, fold):
        return float(recomputed[(variant, model, d, offset, fold)])

    quantum = pd.read_csv(R / "blocked_inner_cv_predictions.csv")
    qacc = {(v, o, f): float(g["Correct"].mean() * 100)
            for (v, o, f), g in quantum[quantum["Model"] == "Quantum (C only)"]
            .groupby(["Variant", "Offset", "Fold"])}
    comps = []
    for name in (RBF, LINEAR, LAPLACIAN):
        comps.append((f"{name}: d=60 minus d=6", name, 60, name, 6))
    comps += [
        ("Linear d=60 minus RBF tuned d=60", LINEAR, 60, RBF, 60),
        ("Linear d=60 minus Laplacian d=60", LINEAR, 60, LAPLACIAN, 60),
        ("Linear d=6 minus Laplacian d=6", LINEAR, 6, LAPLACIAN, 6),
        ("Laplacian d=60 minus Quantum d=6", LAPLACIAN, 60, None, None),
        ("RBF tuned d=60 minus Quantum d=6", RBF, 60, None, None),
        ("Linear d=6 minus Quantum d=6", LINEAR, 6, None, None),
    ]
    inf = []
    for variant in VARIANTS:
        for label, a, da, b, db in comps:
            diffs = np.array([
                acc_of(variant, a, da, o, f) - (qacc[(variant, o, f)] if b is None
                                                else acc_of(variant, b, db, o, f))
                for o in OFFSETS for f in range(K)])
            r = corrected_t(diffs, len(diffs), len(diffs) - 1)
            inf.append({"Variant": variant, "Comparison": label, "Model A": a, "d A": da,
                        "Model B": ("Quantum (C only)" if b is None else b),
                        "d B": (6 if b is None else db),
                        "Offsets with diff < 0": int((diffs < 0).sum()),
                        "Per-offset means": [round(float(v), 4) for v in
                                             diffs.reshape(len(OFFSETS), K).mean(axis=1)],
                        **{k: (round(v, 4) if isinstance(v, float) else v)
                           for k, v in r.items()}})
    inf_df = pd.DataFrame(inf)

    pred_df.to_csv(R / "blocked_dim_sweep_predictions.csv", index=False)
    pick_df.to_csv(R / "blocked_dim_sweep_picks.csv", index=False)
    res_df.to_csv(R / "blocked_dim_sweep_results.csv", index=False)
    inf_df.to_csv(R / "blocked_dim_sweep_inference.csv", index=False)

    print("\n  RESULTS (mean +/- SD over 25 blocked folds, %)")
    print(res_df[["Variant", "Model", "d", "Mean (%)", "SD (%)", "Min (%)", "Max (%)"]]
          .to_string(index=False))
    print("\n  INFERENCE (corrected resampled t, 25 hiệu fold, df=24; p thô, thăm dò)")
    print(inf_df[["Variant", "Comparison", "Mean diff", "SE", "t", "p raw",
                  "CI low", "CI high", "Offsets with diff < 0"]].to_string(index=False))
    print(f"\n  TOTAL runtime: {time.perf_counter() - t_all:.1f} s")
    print(config.SEP)
    return res_df, inf_df


if __name__ == "__main__":
    run()
