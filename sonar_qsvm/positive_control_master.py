"""Master positive-control table with A/B/C for both arms.

Reads ``positive_control_v2_predictions.csv`` (all 14 targets, Fixed prep and
P2 refit) and computes, for every target and mode, the paired comparison
QSVM vs matched RBF using the same A/B/C definitions as ``uncertainty_abc``:

A = corrected resampled t on 10 partitions x 5 outer folds = 50 fold
    differences (df=49); main confirmatory test.
B = pooled out-of-fold bootstrap over the 145 training samples.
C = within-class contiguous-block bootstrap by original row order.

A target pair passes only if:
  * quantum arm: A p < 0.05 and Delta(Q - matched) > 0, AND
  * null arm:    A p < 0.05 and Delta(Q - matched) < 0.
No cell can pass on B/C alone.

Outputs:
  results/positive_control_v2_abc.csv       (target-level, 28 rows)
  results/positive_control_master_v2.csv    (pair-level, 14 rows)
"""
import numpy as np
import pandas as pd

from . import config
from .uncertainty_abc import (compare_frames, _original_row_map)

PRED_PATH = config.RESULTS_DIR / "positive_control_v2_predictions.csv"
SUMMARY_PATH = config.RESULTS_DIR / "positive_control_v2.csv"
OUT_TARGET = config.RESULTS_DIR / "positive_control_v2_abc.csv"
OUT_MASTER = config.RESULTS_DIR / "positive_control_master_v2.csv"

Q_MODEL = "QSVM (C only)"
R_MODEL = "RBF matched (gamma=1.30, C only)"
MODES = ("Fixed prep", "P2 refit")

PAIRS = [
    ("reference (145-dim)", "y_Q (reference)", "y_R (reference)"),
    ("top-1 eigen", "top1_Q", "top1_R"),
    ("top-3 eigen", "top3_Q", "top3_R"),
    ("top-5 eigen", "top5_Q", "top5_R"),
    ("top-10 eigen", "top10_Q", "top10_R"),
    ("centers-5", "centers5_Q", "centers5_R"),
    ("centers-10", "centers10_Q", "centers10_R"),
]

COLS = [
    "Target", "Mode", "QSVM", "Matched RBF", "Delta",
    "A SE", "A p", "B CI low", "B CI high", "C CI low", "C CI high",
]


def main():
    df = pd.read_csv(PRED_PATH)
    df = df.rename(columns={"Sample index (train)": "Sample index"})
    orig_idx, _ = _original_row_map()
    rows = []
    for target in sorted(df["Target"].unique()):
        for mode in MODES:
            sub = df[(df["Target"] == target) & (df["Mode"] == mode)
                     & (df["Model"].isin([Q_MODEL, R_MODEL]))].copy()
            if sub.empty:
                continue
            for col in ("Sample index", "Seed", "Fold", "y_true", "y_pred"):
                if col not in sub.columns:
                    raise KeyError(f"{target}/{mode}: missing {col}")
            res = compare_frames(sub, Q_MODEL, sub, R_MODEL, orig_idx)
            q = sub[sub["Model"] == Q_MODEL]
            r = sub[sub["Model"] == R_MODEL]
            q_mean = float((q["y_true"] == q["y_pred"]).mean() * 100.0)
            r_mean = float((r["y_true"] == r["y_pred"]).mean() * 100.0)
            rows.append({
                "Target": target,
                "Mode": mode,
                "QSVM": round(q_mean, 2),
                "Matched RBF": round(r_mean, 2),
                "Delta": round(res["A mean diff"], 4),
                "A SE": round(res["A SE"], 4),
                "A p": round(res["A p"], 4),
                "B CI low": round(res["B CI low"], 4),
                "B CI high": round(res["B CI high"], 4),
                "C CI low": round(res["C CI low"], 4),
                "C CI high": round(res["C CI high"], 4),
            })
            print(f"{target:18s} {mode:10s} Q={q_mean:6.2f} R={r_mean:6.2f} "
                  f"d={res['A mean diff']:+5.2f} A p={res['A p']:.4f} "
                  f"B=[{res['B CI low']:+.2f},{res['B CI high']:+.2f}] "
                  f"C=[{res['C CI low']:+.2f},{res['C CI high']:+.2f}]")

    tdf = pd.DataFrame(rows, columns=COLS)
    tdf.to_csv(OUT_TARGET, index=False)

    idx = {(r["Target"], r["Mode"]): r for _, r in tdf.iterrows()}
    master = []
    for label, q_target, r_target in PAIRS:
        for mode in MODES:
            q = idx.get((q_target, mode))
            n = idx.get((r_target, mode))
            if q is None or n is None:
                raise RuntimeError(f"missing {label}/{mode}")
            q_pass = bool((q["A p"] < 0.05) and (q["Delta"] > 0))
            n_pass = bool((n["A p"] < 0.05) and (n["Delta"] < 0))
            row = {
                "Pair": label,
                "Mode": mode,
                "QSVM arm": q_target,
                "Null arm": r_target,
                "Q delta": q["Delta"],
                "Q A p": q["A p"],
                "Q B CI low": q["B CI low"],
                "Q B CI high": q["B CI high"],
                "Q C CI low": q["C CI low"],
                "Q C CI high": q["C CI high"],
                "Null delta": n["Delta"],
                "Null A p": n["A p"],
                "Null B CI low": n["B CI low"],
                "Null B CI high": n["B CI high"],
                "Null C CI low": n["C CI low"],
                "Null C CI high": n["C CI high"],
                "Q arm pass (A)": "yes" if q_pass else "no",
                "Null arm pass (A)": "yes" if n_pass else "no",
                "PASS (A only)": "yes" if (q_pass and n_pass) else "no",
            }
            master.append(row)
    mdf = pd.DataFrame(master)
    mdf.to_csv(OUT_MASTER, index=False)

    # Combine with the separately re-run high-g selected-map rows if present.
    hg_path = config.RESULTS_DIR / "positive_control_highg_selected_master.csv"
    if hg_path.exists():
        hg = pd.read_csv(hg_path)
        hg.insert(2, "QSVM arm", "high-g map labels")
        hg.insert(3, "Null arm", "high-g matched-RBF labels")
        combined = pd.concat([mdf, hg], ignore_index=True, sort=False)
        combined.to_csv(config.RESULTS_DIR / "positive_control_master.csv",
                        index=False)
        print(f"wrote combined positive_control_master.csv ({len(combined)} rows)")

    print("\nPair-level A-only PASS:")
    passed = mdf[mdf["PASS (A only)"] == "yes"]
    if passed.empty:
        print("  none")
    else:
        print(passed[["Pair", "Mode"]].to_string(index=False))
    print(f"wrote {OUT_TARGET} ({len(tdf)} rows)")
    print(f"wrote {OUT_MASTER} ({len(mdf)} rows)")


if __name__ == "__main__":
    main()
