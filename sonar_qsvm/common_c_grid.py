"""One common C grid for Quantum (C only) and matched RBF (gamma = 1.30).

Reviewer issue. The main protocol tunes Quantum over C in {0.1, 0.5, 1, 2, 5, 10}
but matched RBF over C in {0.5, 1, 2, 5, 10, 50}: same number of candidates,
different ranges, and Quantum picked its upper boundary (C = 10) in 21 of the 50
outer folds.  This module reruns both models under the union grid

    COMMON_C = [0.1, 0.5, 1, 2, 5, 10, 50]

with everything else taken verbatim from clean_protocol (same outer folds, same
inner folds, preprocessing refit per inner split, first-max tie-breaking).  The
two original-grid models are rerun first as a control and must reproduce
results/clean_protocol_predictions.csv.

Run:   python -m sonar_qsvm.common_c_grid
Out:   results/common_c_grid_results.csv
       results/common_c_grid_predictions.csv
       results/common_c_grid_picks.csv
       results/common_c_grid_inference.csv
"""

import ast
import time

import numpy as np
import pandas as pd
from scipy import stats

from . import config, data
from .clean_protocol import SEEDS, MATCHED_GAMMA, _rbf_fixed_grid, _run_clean_model
from .models import linear_grid
from .quantum_kernel import feature_map

R = config.RESULTS_DIR
COMMON_C = [0.1, 0.5, 1.0, 2.0, 5.0, 10.0, 50.0]

SPECS = [
    {"name": "RBF matched orig grid (validation)", "kind": "sklearn",
     "kernel": "rbf", "grid": _rbf_fixed_grid(MATCHED_GAMMA), "Group": "validation"},
    {"name": "Linear orig grid (validation)", "kind": "sklearn",
     "kernel": "linear", "grid": linear_grid(), "Group": "validation"},
    {"name": "RBF matched common C", "kind": "sklearn", "kernel": "rbf",
     "grid": [{"C": c, "gamma": MATCHED_GAMMA} for c in COMMON_C], "Group": "common"},
    {"name": "Quantum common C", "kind": "quantum", "circuit": feature_map,
     "grid": [{"C": c} for c in COMMON_C], "Group": "common"},
]

FACTOR = 1.0 / 50 + 29 / 116
DF = 49


def corrected_t(diffs):
    d = np.asarray(diffs, dtype=float)
    se = float(np.sqrt(FACTOR * np.var(d, ddof=1)))
    m = float(d.mean())
    t = m / se if se > 1e-12 else 0.0
    tcrit = float(stats.t.ppf(0.975, DF))
    return {"Mean diff": m, "SE": se, "t": t, "df": DF,
            "p raw": float(2 * stats.t.sf(abs(t), DF)),
            "CI low": m - tcrit * se, "CI high": m + tcrit * se,
            "MDE80": float((tcrit + stats.t.ppf(0.80, DF)) * se)}


def fold_acc(df):
    """(model, seed, fold) -> accuracy (%)."""
    c = df["y_true"].values == df["y_pred"].values
    out = {}
    for (m, s, f), g in df.assign(c=c).groupby(["Model", "Seed", "Fold"]):
        out[(m, int(s), int(f))] = float(g["c"].mean() * 100)
    return out


def diff(acc, a, b):
    return np.array([acc[(a, s, f)] - acc[(b, s, f)] for s in SEEDS for f in range(5)])


def main():
    t_all = time.perf_counter()
    X, y = data.load_raw()
    split = data.make_split(X, y)
    Xr, yr = split.X_train_raw, split.y_train
    print(config.SEP)
    print("  LƯỚI C CHUNG CHO QUANTUM VÀ MATCHED RBF")
    print(config.SEP)
    print(f"  COMMON_C = {COMMON_C}; outer 5-fold x 10 partition (seed {SEEDS[0]}..{SEEDS[-1]}), "
          f"inner 5-fold seed {config.INNER_SEED}")

    results, preds, picks = [], [], []
    for spec in SPECS:
        t0 = time.perf_counter()
        per_seed = []
        for seed in SEEDS:
            folds, pk, rows = _run_clean_model(Xr, yr, spec, seed)
            per_seed.append(float(np.mean(folds)))
            preds.extend(rows)
            picks.extend(pk)
            print(f"  {spec['name']:34s} seed={seed}  {per_seed[-1]:6.2f}  "
                  f"folds={[round(f, 2) for f in folds]}", flush=True)
        results.append({"Model": spec["name"], "Group": spec["Group"],
                        "Grid": str([p["C"] for p in spec["grid"]]),
                        "Mean across seeds (%)": round(float(np.mean(per_seed)), 2),
                        "SD across seeds (%)": round(float(np.std(per_seed)), 2),
                        "Min (%)": round(float(np.min(per_seed)), 2),
                        "Max (%)": round(float(np.max(per_seed)), 2),
                        "Runtime (s)": round(time.perf_counter() - t0, 1)})
        pd.DataFrame(results).to_csv(R / "common_c_grid_results.csv", index=False)
        pd.DataFrame(preds).to_csv(R / "common_c_grid_predictions.csv", index=False)
        pd.DataFrame(picks).to_csv(R / "common_c_grid_picks.csv", index=False)
        print(f"  => {spec['name']:34s} {results[-1]['Mean across seeds (%)']:6.2f} "
              f"± {results[-1]['SD across seeds (%)']:4.2f} "
              f"({results[-1]['Runtime (s)']} s)\n", flush=True)

    # ---------------------------------------------------------- validation
    old = pd.read_csv(R / "clean_protocol_predictions.csv")
    acc_old = fold_acc(old)
    acc_new = fold_acc(pd.DataFrame(preds))
    acc_all = {**acc_old, **acc_new}
    checks = []
    for new, ref in [("RBF matched orig grid (validation)", "RBF C only gamma=1.30"),
                     ("Linear orig grid (validation)", "Linear (C)")]:
        d = max(abs(acc_new[(new, s, f)] - acc_old[(ref, s, f)])
                for s in SEEDS for f in range(5))
        checks.append({"Model": new, "Reference": ref, "Max abs fold diff": d,
                       "Match": bool(d < 0.01)})
        print(f"  Kiểm chứng {new}: max|diff| so với {ref} = {d:.2e}", flush=True)
    if not all(c["Match"] for c in checks):
        raise RuntimeError("Chạy đối chứng không tái tạo được clean_protocol_predictions.csv")

    # ---------------------------------------------------------- inference
    rows = []
    Q0, M0 = "Quantum (C only)", "RBF C only gamma=1.30"
    Q1, M1 = "Quantum common C", "RBF matched common C"
    comps = [
        ("Quantum − matched RBF (original grids)", Q0, M0),
        ("Quantum − matched RBF (common grid)", Q1, M1),
        ("Quantum common − Quantum original", Q1, Q0),
        ("RBF matched common − RBF matched original", M1, M0),
        ("Quantum common − Linear (original)", Q1, "Linear (C)"),
        ("Quantum original − Linear (original)", Q0, "Linear (C)"),
    ]
    for name, a, b in comps:
        r = corrected_t(diff(acc_all, a, b))
        rows.append({"Comparison": name, "Model A": a, "Model B": b,
                     **{k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()}})
    inf = pd.DataFrame(rows)
    inf.to_csv(R / "common_c_grid_inference.csv", index=False)
    print("\n  Suy luận (corrected-t, 50 hiệu fold, df=49):")
    print(inf.to_string(index=False))

    # ------------------------------------------------ selected-C distribution
    pk = pd.DataFrame(picks)
    pk["C"] = pk["Selected"].map(lambda s: float(ast.literal_eval(s)["C"]))
    pk["Grid"] = pk["Model"].map(lambda m: "common" if "common" in m else "original")
    dist = []
    for (name, grid), g in pk.groupby(["Model", "Grid"]):
        vc = g["C"].value_counts().sort_index()
        for c in vc.index:
            dist.append({"Model": name, "Grid": grid, "C": c, "Count": int(vc[c]),
                         "Share (%)": round(100 * vc[c] / len(g), 1),
                         "N folds": len(g)})
    dist = pd.DataFrame(dist)
    dist.to_csv(R / "common_c_grid_picks_distribution.csv", index=False)
    print("\n  Phân bố C được chọn (50 outer fold):")
    print(dist.pivot(index=["Model", "Grid"], columns="C", values="Count").fillna(0).astype(int).to_string())
    print(f"\n  Tổng thời gian: {time.perf_counter() - t_all:.1f} s")
    print(config.SEP)


if __name__ == "__main__":
    main()
