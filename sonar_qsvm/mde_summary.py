"""Minimum detectable effect (MDE) at 80% power for the main comparisons.

For a two-sided alpha=0.05 test with power 0.80:
  A: MDE = (t_{0.975, df} + t_{0.80, df}) * SE_A, df = N_folds - 1.
  B/C: normal approximation MDE = (z_{0.975} + z_{0.80}) * SE_B/C.
The SEs are taken from the stored A/B/C tables; no number is invented.

These are design-sensitivity quantities computed after the exploratory phase.
They do NOT define an equivalence margin and do not turn a non-significant
comparison into evidence of equivalence.

Outputs: results/mde_results.csv
"""
import numpy as np
import pandas as pd
from scipy import stats

from . import config

UNC = config.RESULTS_DIR / "uncertainty_abc.csv"
BLK = config.RESULTS_DIR / "blocked_k5_inference.csv"
OUT = config.RESULTS_DIR / "mde_results.csv"

Z = stats.norm.ppf(0.975) + stats.norm.ppf(0.80)


def mde_t(se, df):
    return float((stats.t.ppf(0.975, df) + stats.t.ppf(0.80, df)) * se)


def main():
    rows = []
    unc = pd.read_csv(UNC)
    want = [
        ("Quantum vs matched RBF", "P2 clean nested"),
        ("Quantum vs RBF tuned", "P2 clean nested"),
        ("Quantum vs Polynomial", "P2 clean nested"),
        ("Quantum vs Linear", "P2 clean nested"),
        ("Block RBF matched vs BTQK", "P2 60-D/BTQK"),
    ]
    for comp, prot in want:
        r = unc[(unc["Comparison"] == comp) & (unc["Protocol"] == prot)]
        if len(r) != 1:
            raise RuntimeError(f"missing/duplicate {comp}/{prot}")
        r = r.iloc[0]
        df = int(r["N_folds"]) - 1
        rows.append({
            "Comparison": comp, "Protocol": prot,
            "N_folds": int(r["N_folds"]), "df": df,
            "Mean diff": float(r["A mean diff"]),
            "SE_A": float(r["A SE"]), "MDE_A_80": round(mde_t(r["A SE"], df), 3),
            "SE_B": float(r["B SE"]), "MDE_B_80": round(Z * float(r["B SE"]), 3),
            "SE_C": float(r["C SE"]), "MDE_C_80": round(Z * float(r["C SE"]), 3),
            "Note": ("MDE at two-sided alpha=0.05, power 80%; post-hoc "
                     "sensitivity, no equivalence margin."),
        })

    blk = pd.read_csv(BLK)
    for comp in ("Quantum vs matched RBF", "Quantum vs Linear"):
        r = blk[blk["Comparison"] == comp].iloc[0]
        df = int(r["N_folds"]) - 1
        rows.append({
            "Comparison": f"Blocked K=5: {comp}",
            "Protocol": "Blocked K=5 (5 offsets)",
            "N_folds": int(r["N_folds"]), "df": df,
            "Mean diff": float(r["A mean diff"]),
            "SE_A": float(r["A SE"]), "MDE_A_80": round(mde_t(r["A SE"], df), 3),
            "SE_B": float(r["B SE"]), "MDE_B_80": round(Z * float(r["B SE"]), 3),
            "SE_C": float(r["C SE"]), "MDE_C_80": round(Z * float(r["C SE"]), 3),
            "Note": ("Blocked K=5 A: 25 fold diffs, df=24. Post-hoc "
                     "sensitivity, no equivalence margin."),
        })

    out = pd.DataFrame(rows)
    out.to_csv(OUT, index=False)
    print(out.to_string(index=False))
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
