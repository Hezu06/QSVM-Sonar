"""Blocked K=5 sensitivity with A/B/C inference.

The main blocked table averages 20 configs (K in {4,5,6,8} x offset 0..4),
whereas the random reference uses 10 partitions of 5-fold CV.  This module
separately evaluates the K=5 blocked slices (offset 0..4), so fold count and
training/validation sizes match the random 5-fold protocol (29 validation
samples on average, 116 training samples), and computes paired A/B/C for the
key blocked comparisons.

A (corrected resampled t): 5 offsets x 5 folds = 25 paired fold differences.
    SE = sqrt((1/(5*5) + 29/116) * var(diff)), df=24, two-sided p.
B: pooled out-of-fold bootstrap over 145 samples (mean correctness across the
    5 offsets; paired; 10,000 resamples, seed 20261216).
C: within-class contiguous-block bootstrap by original row order (10,000
    resamples, seed 20261217).

Prediction rows cover every sample once per offset for each model, so they can
be reused to recompute the fold accuracies already stored in
``blocked_repeated_configs.csv``; this module asserts that agreement.

Outputs:
  results/blocked_k5_predictions.csv
  results/blocked_k5_results.csv
  results/blocked_k5_inference.csv
"""
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import accuracy_score

from . import config, data
from .blocked_cv_sensitivity import _original_train_order
from .blocked_repeated import (NESTED_MODELS, _select_model, _score_model,
                               blocked_folds)
from .clean_protocol import _check_state_backend
from .uncertainty_abc import (_block_bootstrap_draws, _block_bootstrap_mean,
                              _class_blocks, _original_row_map)

K = 5
OFFSETS = list(range(5))
N_BOOT = 10_000
SEED_B = 20261216
SEED_C = 20261217
N_TEST = 29
N_TRAIN = 116
FACTOR = 1.0 / (K * len(OFFSETS)) + N_TEST / N_TRAIN

PRED_PATH = config.RESULTS_DIR / "blocked_k5_predictions.csv"
RESULTS_PATH = config.RESULTS_DIR / "blocked_k5_results.csv"
INFER_PATH = config.RESULTS_DIR / "blocked_k5_inference.csv"
CONFIGS_PATH = config.RESULTS_DIR / "blocked_repeated_configs.csv"
REF_PATH = config.RESULTS_DIR / "blocked_repeated_results.csv"

COMPARISONS = [
    ("Quantum vs matched RBF", "Quantum (C only)", "RBF C only gamma=1.30"),
    ("Quantum vs RBF tuned", "Quantum (C only)", "RBF tuned (C,gamma)"),
    ("Quantum vs Polynomial", "Quantum (C only)", "Polynomial (d,C,gamma)"),
    ("Quantum vs Linear", "Quantum (C only)", "Linear (C)"),
]


def _corrected_t(d):
    d = np.asarray(d, dtype=float)
    if len(d) != K * len(OFFSETS):
        raise RuntimeError(f"expected 25 fold diffs, got {len(d)}")
    mean_d = float(d.mean())
    var_d = float(d.var(ddof=1))
    se = float(np.sqrt(FACTOR * var_d))
    t = float(mean_d / se) if se > 1e-12 else (0.0 if abs(mean_d) < 1e-12
                                               else float(np.inf))
    df = len(d) - 1
    p = float(2 * stats.t.sf(abs(t), df)) if np.isfinite(t) else 0.0
    return {"mean": mean_d, "sd": float(np.sqrt(var_d)), "se": se, "t": t,
            "p": p, "df": df, "factor": FACTOR, "n": len(d)}


def run():
    _check_state_backend()
    X, y = data.load_raw()
    split = data.make_split(X, y)
    Xr, yr = split.X_train_raw, split.y_train
    orig = _original_train_order(X, y, split)
    orig_idx, _ = _original_row_map()

    configs = []
    for offset in OFFSETS:
        folds = blocked_folds(yr, orig, K, offset)
        assert len(folds) == K
        seen = np.concatenate([va for _, va in folds])
        assert len(seen) == len(yr) and len(np.unique(seen)) == len(yr)
        configs.append((offset, folds))

    pred_rows = []
    fold_acc = {}
    for name, kind in NESTED_MODELS:
        for offset, folds in configs:
            for k, (tr, va) in enumerate(folds):
                params, _ = _select_model(kind, Xr[tr], yr[tr])
                acc, pred = _score_model(kind, Xr, yr, tr, va, params)
                fold_acc[(name, offset, k)] = float(acc)
                for i, idx in enumerate(va):
                    pred_rows.append({
                        "Model": name, "Offset": int(offset), "Fold": int(k),
                        "Sample index": int(idx),
                        "y_true": int(yr[idx]), "y_pred": int(pred[i]),
                        "Correct": int(int(pred[i]) == int(yr[idx])),
                    })
            print(f"{name:26s} K=5 off={offset} "
                  f"mean={np.mean([fold_acc[(name, offset, k)] for k in range(K)]):.2f}",
                  flush=True)

    pdf = pd.DataFrame(pred_rows)
    pdf.to_csv(PRED_PATH, index=False)

    # Validate completeness and reproduce blocked_repeated_configs.csv.
    old = pd.read_csv(CONFIGS_PATH)
    old = old[(old["K"] == K)].copy()
    for name, _ in NESTED_MODELS:
        for offset in OFFSETS:
            g = pdf[(pdf.Model == name) & (pdf.Offset == offset)]
            if len(g) != len(yr) or g["Sample index"].nunique() != len(yr):
                raise RuntimeError(f"{name} off={offset}: incomplete predictions")
            for k in range(K):
                gk = g[g.Fold == k]
                if len(gk) != int((g.Fold == k).sum()):
                    raise RuntimeError("fold validation overlap")
            # compare mean of fold accuracies (unweighted, as stored) to table
            acc = float(np.mean([fold_acc[(name, offset, k)] for k in range(K)]))
            row = old[(old.Model == name) & (old.Offset == offset)]
            if len(row) != 1:
                raise RuntimeError(f"stored config row missing: {name} {offset}")
            if abs(acc - float(row.iloc[0]["Mean (%)"])) > 0.02:
                raise RuntimeError(
                    f"fold-mean mismatch {name} off={offset}: {acc:.3f} vs "
                    f"{float(row.iloc[0]['Mean (%)']):.3f}")

    # Model summary table: K=5 blocked vs random reference.
    ref = pd.read_csv(REF_PATH).set_index("Model")
    rows = []
    for name, _ in NESTED_MODELS:
        per_cfg = []
        for offset in OFFSETS:
            acc = float(np.mean([fold_acc[(name, offset, k)] for k in range(K)]))
            per_cfg.append(acc)
        rows.append({
            "Model": name,
            "Blocked K=5 mean (%)": round(float(np.mean(per_cfg)), 2),
            "Blocked K=5 SD (%)": round(float(np.std(per_cfg)), 2),
            "Blocked K=5 min (%)": round(float(np.min(per_cfg)), 2),
            "Blocked K=5 max (%)": round(float(np.max(per_cfg)), 2),
            "Random reference mean (%)": float(ref.loc[name, "Random reference mean (%)"]),
            "Random reference SD (%)": float(ref.loc[name, "Random reference SD (%)"]),
            "Degradation random-blocked (pp)": round(
                float(ref.loc[name, "Random reference mean (%)"]) - float(np.mean(per_cfg)), 2),
            "N configs": len(OFFSETS),
        })
    # Baselines were already evaluated on the same K=5 blocked folds in
    # blocked_repeated_configs.csv; summarize them without rerunning.
    for name in ("1-NN (6-PC angle)", "1-NN (60-D standardised)",
                 "Majority class"):
        sub = old[(old.Model == name) & (old.K == K)].sort_values("Offset")
        if len(sub) != len(OFFSETS):
            raise RuntimeError(f"baseline K=5 rows missing: {name}")
        per_cfg = [float(x) for x in sub["Mean (%)"].values]
        rows.append({
            "Model": name,
            "Blocked K=5 mean (%)": round(float(np.mean(per_cfg)), 2),
            "Blocked K=5 SD (%)": round(float(np.std(per_cfg)), 2),
            "Blocked K=5 min (%)": round(float(np.min(per_cfg)), 2),
            "Blocked K=5 max (%)": round(float(np.max(per_cfg)), 2),
            "Random reference mean (%)": float(ref.loc[name, "Random reference mean (%)"]),
            "Random reference SD (%)": float(ref.loc[name, "Random reference SD (%)"]),
            "Degradation random-blocked (pp)": round(
                float(ref.loc[name, "Random reference mean (%)"]) - float(np.mean(per_cfg)), 2),
            "N configs": len(OFFSETS),
        })
    rdf = pd.DataFrame(rows)
    rdf.to_csv(RESULTS_PATH, index=False)

    # A/B/C comparisons.
    out = []
    for label, a, b in COMPARISONS:
        diffs = []
        for offset in OFFSETS:
            for k in range(K):
                diffs.append(fold_acc[(a, offset, k)] - fold_acc[(b, offset, k)])
        A = _corrected_t(diffs)

        ca = pdf[pdf.Model == a].groupby("Sample index")["Correct"].mean()
        cb = pdf[pdf.Model == b].groupby("Sample index")["Correct"].mean()
        ca = ca.reindex(np.arange(len(yr)))
        cb = cb.reindex(np.arange(len(yr)))
        if ca.isna().any() or cb.isna().any():
            raise RuntimeError(f"{label}: missing sample correctness")
        d = (ca.values - cb.values)
        rng = np.random.default_rng(SEED_B)
        idx = rng.integers(0, len(d), size=(N_BOOT, len(d)))
        boot_b = d[idx].mean(axis=1) * 100.0
        b_lo, b_hi = np.percentile(boot_b, [2.5, 97.5])

        blocks = _class_blocks(yr, orig_idx)
        draws = _block_bootstrap_draws(blocks)
        boot_c = _block_bootstrap_mean(d, blocks, draws)
        c_lo, c_hi = np.percentile(boot_c, [2.5, 97.5])
        out.append({
            "Comparison": label,
            "N_folds": K * len(OFFSETS),
            "A mean diff": round(A["mean"], 4),
            "A SE": round(A["se"], 4),
            "A t": round(A["t"], 4),
            "A p": round(A["p"], 4),
            "B delta": round(float(d.mean() * 100.0), 4),
            "B CI low": round(float(b_lo), 4),
            "B CI high": round(float(b_hi), 4),
            "B SE": round(float(boot_b.std(ddof=1)), 4),
            "C delta": round(float(d.mean() * 100.0), 4),
            "C CI low": round(float(c_lo), 4),
            "C CI high": round(float(c_hi), 4),
            "C SE": round(float(boot_c.std(ddof=1)), 4),
            "Note": ("Blocked K=5, offsets 0..4; A: 25 fold diffs, df=24, "
                     f"factor 1/25+29/116={FACTOR:.4f}; B/C over 145 samples "
                     "averaged over 5 offsets; pair is within blocked, not "
                     "random vs blocked."),
        })
        print(f"{label:28s} A={A['mean']:+6.2f} p={A['p']:.4f} "
              f"B=[{b_lo:+.2f},{b_hi:+.2f}] C=[{c_lo:+.2f},{c_hi:+.2f}]")

    idf = pd.DataFrame(out)
    idf.to_csv(INFER_PATH, index=False)
    print(f"wrote {PRED_PATH} ({len(pdf)} rows)")
    print(f"wrote {RESULTS_PATH} ({len(rdf)} rows)")
    print(f"wrote {INFER_PATH} ({len(idf)} rows)")


if __name__ == "__main__":
    run()
