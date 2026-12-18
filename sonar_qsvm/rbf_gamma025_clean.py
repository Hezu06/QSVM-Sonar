"""RBF C-only at γ = 0.25 on the 10 partitions — is the ablation gap bandwidth?

The circuit ablation reports (ablation_repeats_sensitivity.csv)
    RY-only                73.86 ± 1.78
    Full (RY + 10 CNOT)    76.76 ± 1.83   → gap +2.90 pp
The bandwidth study says the RY-only kernel is CKA-identical to RBF at
γ ≈ 0.25 (CKA 0.999) and the full map is closest to RBF at γ ≈ 1.31
(CKA 0.892).  If an RBF at those two bandwidths reproduces the two ablation
numbers, the +2.9 pp gap is a bandwidth effect, not an entanglement effect.

This module runs RBF C-only at γ = 0.25 and γ = 1.30 on exactly the 10 outer
partitions (seeds 42..51), with two protocols, both clearly labelled:

  * "existing"      — same as ``nested_repeats._nested_rbf_fixed``:
                      preprocessing fit once on outer-train, inner 5-fold
                      (seed 7) selects C on the outer-train features, outer
                      validation scored once.
  * "clean-inner-refit" — same as ``inner_refit_sensitivity.py``: preprocessing
                      refit on every inner-train before selecting C, then refit
                      on outer-train for the outer score.  No outer-validation
                      point enters any fit or selection.

Two C grids are run because the comparison is not symmetric in the literature:
the RBF C-only rows of nested_repeats_results.csv use config.RBF_C_GRID, while
the circuit ablation uses config.QUANTUM_C_GRID.  Reporting both shows whether
the conclusion depends on the C grid.

The γ = 1.30 rows double as a replication check: the "existing" protocol must
reproduce the published 77.17 ± 1.84 from nested_repeats_results.csv exactly.

Chạy:  python -m sonar_qsvm.rbf_gamma025_clean
Xuất:  results/rbf_gamma025_clean.csv
"""

import time

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score
from sklearn.model_selection import StratifiedKFold
from sklearn.svm import SVC

from . import config, data
from .preprocessing import Preprocessor

SEEDS = list(range(config.RANDOM_STATE, config.RANDOM_STATE + 10))
GAMMAS = [0.25, 1.30]
C_GRIDS = {
    "RBF_C_GRID": config.RBF_C_GRID,
    "QUANTUM_C_GRID": config.QUANTUM_C_GRID,
}


# ------------------------------------------------------------ clean protocol
def _inner_folds(y):
    inner = StratifiedKFold(config.INNER_SPLITS, shuffle=True,
                            random_state=config.INNER_SEED)
    return list(inner.split(np.zeros(len(y)), y))


def _select_clean(X_raw, y, gamma, c_grid):
    scores = np.zeros(len(c_grid))
    for itr, iva in _inner_folds(y):
        prep = Preprocessor().fit(X_raw[itr])
        A = prep.transform(X_raw[itr])
        B = prep.transform(X_raw[iva])
        for j, c in enumerate(c_grid):
            pred = SVC(kernel="rbf", C=c, gamma=gamma).fit(
                A, y[itr]).predict(B)
            scores[j] += accuracy_score(y[iva], pred)
    return c_grid[int(np.argmax(scores))]


def _score_clean(X_raw, y, tr, va, gamma, c):
    prep = Preprocessor().fit(X_raw[tr])
    A = prep.transform(X_raw[tr])
    B = prep.transform(X_raw[va])
    pred = SVC(kernel="rbf", C=c, gamma=gamma).fit(A, y[tr]).predict(B)
    return accuracy_score(y[va], pred) * 100


def _run_clean(X_raw, y, gamma, c_grid, seed):
    outer = StratifiedKFold(config.N_SPLITS, shuffle=True, random_state=seed)
    scores, picks = [], []
    for tr, va in outer.split(X_raw, y):
        best = _select_clean(X_raw[tr], y[tr], gamma, c_grid)
        scores.append(_score_clean(X_raw, y, tr, va, gamma, best))
        picks.append(best)
    return scores, picks


# ------------------------------------------------------------ existing protocol
def _run_existing(X_raw, y, gamma, c_grid, seed):
    """Replicates nested_repeats._nested_rbf_fixed exactly."""
    outer = StratifiedKFold(config.N_SPLITS, shuffle=True, random_state=seed)
    inner = StratifiedKFold(config.INNER_SPLITS, shuffle=True,
                            random_state=config.INNER_SEED)
    scores, picks = [], []
    for tr, va in outer.split(X_raw, y):
        prep = Preprocessor().fit(X_raw[tr])
        A = prep.transform(X_raw[tr])
        B = prep.transform(X_raw[va])
        yt = y[tr]
        best_score, best_c = -1.0, c_grid[0]
        for c in c_grid:
            m = float(np.mean([
                accuracy_score(yt[iv], SVC(kernel="rbf", C=c, gamma=gamma).fit(
                    A[it], yt[it]).predict(A[iv]))
                for it, iv in inner.split(A, yt)]))
            if m > best_score:
                best_score, best_c = m, c
        scores.append(accuracy_score(
            y[va], SVC(kernel="rbf", C=best_c, gamma=gamma).fit(
                A, yt).predict(B)) * 100)
        picks.append(best_c)
    return scores, picks


def _row(name, protocol, gamma, c_grid_name, c_grid, per_seed, picks, source):
    if len(per_seed):
        mean = round(float(np.mean(per_seed)), 2)
        sd = round(float(np.std(per_seed)), 2)
        mn = round(float(np.min(per_seed)), 2)
        mx = round(float(np.max(per_seed)), 2)
        per = str([round(v, 2) for v in per_seed])
    else:
        mean = sd = mn = mx = np.nan
        per = ""
    return {
        "Config": name,
        "Protocol": protocol,
        "Gamma": gamma,
        "C grid": f"{c_grid_name} {c_grid}" if len(c_grid) else "—",
        "Mean across seeds (%)": mean,
        "SD across seeds (%)": sd,
        "Min (%)": mn,
        "Max (%)": mx,
        "Per-seed means": per,
        "C picks (per seed)": str(picks),
        "Source": source,
    }


def main():
    t0 = time.perf_counter()
    print(config.SEP)
    print("  RBF C-ONLY TẠI γ=0.25 & γ=1.30 — 10 PARTITION")
    print(config.SEP)
    X, y = data.load_raw()
    split = data.make_split(X, y)
    Xr, yr = split.X_train_raw, split.y_train
    print(f"  145 train samples; seeds {SEEDS[0]}..{SEEDS[-1]}; "
          f"inner {config.INNER_SPLITS}-fold seed {config.INNER_SEED}")

    rows = []
    for protocol, runner in [
        ("existing (preprocessing fit on outer-train)",
         _run_existing),
        ("clean-inner-refit (preprocessing refit on every inner-train)",
         _run_clean),
    ]:
        for gamma in GAMMAS:
            for grid_name, c_grid in C_GRIDS.items():
                per_seed, picks = [], []
                for seed in SEEDS:
                    folds, pk = runner(Xr, yr, gamma, c_grid, seed)
                    m = float(np.mean(folds))
                    per_seed.append(m)
                    picks.append(pk)
                    print(f"  γ={gamma:.2f} {grid_name:14s} "
                          f"{protocol[:12]:12s} seed={seed}  {m:6.2f}  "
                          f"picks={pk}", flush=True)
                rows.append(_row(
                    f"RBF C only gamma={gamma:.2f}", protocol, gamma,
                    grid_name, c_grid, per_seed, picks, "computed here"))
                print(f"  => γ={gamma:.2f} {grid_name:14s} "
                      f"{protocol[:12]:12s} {rows[-1]['Mean across seeds (%)']:6.2f} "
                      f"± {rows[-1]['SD across seeds (%)']:.2f}", flush=True)

    # ------------------------------------------------------------ references
    abl_path = config.RESULTS_READ_DIR / "ablation_repeats_sensitivity.csv"
    abl = pd.read_csv(abl_path) if abl_path.exists() else None
    ref_ry = ref_full = np.nan
    if abl is not None:
        hit = abl[abl["Configuration"] == "Single-qubit RY encoding"]
        if len(hit):
            ref_ry = float(hit.iloc[0]["Mean across seeds (%)"])
        hit = abl[abl["Configuration"] == "Full (RY + 10 CNOT)"]
        if len(hit):
            ref_full = float(hit.iloc[0]["Mean across seeds (%)"])
        for _, h in abl.iterrows():
            rows.append(_row(
                f"Reference: {h['Configuration']}", "existing ablation",
                np.nan, "—", [], [], "", abl_path.name))
            rows[-1].update({
                "Mean across seeds (%)": float(h["Mean across seeds (%)"]),
                "SD across seeds (%)": float(h["SD across seeds (%)"]),
                "Min (%)": float(h["Min (%)"]),
                "Max (%)": float(h["Max (%)"]),
                "Per-seed means": h["Per-seed means"],
                "C picks (per seed)": "",
            })

    rep_path = config.RESULTS_READ_DIR / "nested_repeats_results.csv"
    ref_rbf130 = np.nan
    if rep_path.exists():
        rep = pd.read_csv(rep_path)
        hit = rep[rep["Model"] == "RBF C only gamma=1.30"]
        if len(hit):
            ref_rbf130 = float(hit.iloc[0]["Mean across seeds (%)"])
            rows.append(_row(
                "Reference: RBF C only gamma=1.30", "existing nested_repeats",
                1.30, "RBF_C_GRID", config.RBF_C_GRID, [], [], rep_path.name))
            rows[-1].update({
                "Mean across seeds (%)": ref_rbf130,
                "SD across seeds (%)": float(hit.iloc[0]["SD across seeds (%)"]),
                "Min (%)": float(hit.iloc[0]["Min (%)"]),
                "Max (%)": float(hit.iloc[0]["Max (%)"]),
                "Per-seed means": hit.iloc[0]["Per-seed means"],
            })

    out = pd.DataFrame(rows)
    out["Delta vs RY-only reference (pp)"] = (
        out["Mean across seeds (%)"] - ref_ry).round(2)
    out["Delta vs Full reference (pp)"] = (
        out["Mean across seeds (%)"] - ref_full).round(2)
    out.to_csv(config.RESULTS_DIR / "rbf_gamma025_clean.csv", index=False)

    # ------------------------------------------------------------ verdict
    print("\n" + config.SEP)
    print("  SO SÁNH VỚI ABLATION (single-qubit RY vs Full)")
    print(config.SEP)
    print(f"  RY-only reference {ref_ry:.2f}; Full reference {ref_full:.2f}; "
          f"ablation gap {ref_full - ref_ry:+.2f} pp")
    print(f"  RBF γ=1.30 existing-protocol reference {ref_rbf130:.2f}")
    for r in out.to_dict("records"):
        if r["Source"] == "computed here":
            print(f"  {r['Config']:24s} {r['Protocol'][:12]:12s} "
                  f"{r['C grid'][:20]:20s} {r['Mean across seeds (%)']:6.2f} "
                  f"± {r['SD across seeds (%)']:4.2f}  "
                  f"vs RY {r['Delta vs RY-only reference (pp)']:+6.2f}  "
                  f"vs Full {r['Delta vs Full reference (pp)']:+6.2f}")
    print(f"\n  Runtime: {time.perf_counter() - t0:.1f} s")
    print(f"Xong. Kết quả ghi vào {config.RESULTS_DIR}")


if __name__ == "__main__":
    main()
