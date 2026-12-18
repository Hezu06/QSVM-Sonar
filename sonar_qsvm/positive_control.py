"""Positive control: synthetic labels generated from a pre-registered kernel.

Review point 1: the paper never shows that its evaluation pipeline is *sensitive*
to the kernel that generated the labels. If the pipeline returns ~77 % on data
whose labels are a kernel ridge function of a specific kernel, then a difference
between two pipelines can be trusted; if both kernels return the same accuracy
regardless of which one generated the labels, the pipeline is not demonstrably
sensitive and the real-data comparison cannot be interpreted as kernel-driven.

PRE-REGISTRATION (fixed before any accuracy was computed)
    alpha seed          = 2024
    fallback seed       = 2025, used only if the balance rule fails, once
    balance rule        = each class must have >= 40 of the 145 samples
    matched RBF gamma   = 1.30  (the CKA-matched bandwidth of the full map)
    outer / inner folds = 5 / 5, inner seed 7, outer seeds 42..51
    verdict rule        = PASS if on y_Q the QSVM mean exceeds matched RBF by
                          >= 1.0 pp with at least 8/10 seeds positive, AND on
                          y_R matched RBF >= QSVM (mean delta <= 0) with at
                          least 8/10 seeds non-positive.  REVERSED if the y_Q
                          delta is <= 0 and the y_R delta > 0, both with 8/10
                          consistency (the ordering flips).  FAIL_RBF_BOTH if
                          both deltas are <= 0 with 8/10 consistency (the
                          classical matched kernel is ahead on both synthetic
                          problems).  PARITY / INCONCLUSIVE otherwise.  The
                          rule is reported, not applied post hoc to choose a
                          seed: there is exactly one pre-registered alpha.

Data-generating process (DGP), training samples only (145), never the holdout:
    A        = StandardScaler -> PCA(6) -> MinMax([0, pi]) fit on the 145 train
    K_Q      = |<phi(x_i)|phi(x_j)>|^2          (6-qubit adjacent ZZ map)
    K_RBF    = exp(-1.30 ||x_i - x_j||^2)
    f_k      = K_k alpha, centred by its own mean
    y_k      = sign(f_k - median(f_k)),  k in {Q, RBF1.30}
The same alpha is used for both kernels, so the only difference between the two
synthetic problems is the kernel.  y_Q and y_R are then treated as fixed labels
and the clean nested protocol of ``inner_refit_sensitivity.py`` is run:
preprocessing is refit on every inner-train, the outer-validation point never
enters any fit or selection step, and the holdout is never touched.

Chạy:  python -m sonar_qsvm.positive_control
Xuất:  results/positive_control_results.csv
       results/positive_control_predictions.csv
"""

import time

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score
from sklearn.metrics.pairwise import rbf_kernel
from sklearn.model_selection import StratifiedKFold
from sklearn.svm import SVC

from . import config, data
from .diagnostics import cka
from .models import rbf_grid
from .preprocessing import Preprocessor
from .quantum_kernel import feature_map, gram, states

ALPHA_SEED = 2024
ALPHA_SEED_FALLBACK = 2025
MIN_CLASS = 40
MATCHED_GAMMA = 1.30
SEEDS = list(range(config.RANDOM_STATE, config.RANDOM_STATE + 10))

# C grids: quantum uses the project grid; the matched RBF uses the project RBF
# grid.  A C-only comparison still has an asymmetric grid, so the RBF is also
# run on the quantum grid as a sensitivity row (see main).
QUANTUM_C_GRID = config.QUANTUM_C_GRID
RBF_C_GRID = config.RBF_C_GRID


# --------------------------------------------------------------- DGP
def make_synthetic_labels(X_raw: np.ndarray, seed: int) -> dict:
    """Two label vectors from one pre-registered alpha and two kernels."""
    prep = Preprocessor().fit(X_raw)             # unlabelled: no label leakage
    A = prep.transform(X_raw)
    K_q = gram(states(A, feature_map))
    K_r = rbf_kernel(A, gamma=MATCHED_GAMMA)
    alpha = np.random.default_rng(seed).standard_normal(len(A))

    out = {"alpha_seed": seed, "n": len(A)}
    for tag, K in (("Q", K_q), ("R", K_r)):
        f = K @ alpha
        f = f - f.mean()
        med = float(np.median(f))
        out[f"f_{tag}"] = f
        out[f"y_{tag}"] = np.where(f > med, 1, -1)
        out[f"median_{tag}"] = med
        out[f"n_pos_{tag}"] = int((out[f"y_{tag}"] == 1).sum())
        out[f"n_neg_{tag}"] = int((out[f"y_{tag}"] == -1).sum())
    out["K_q"] = K_q
    out["K_r"] = K_r
    out["alpha"] = alpha
    out["A"] = A
    out["agreement"] = float(np.mean(out["y_Q"] == out["y_R"]))
    out["cka_kernels"] = float(cka(K_q, K_r))
    return out


def _balance_ok(dgp: dict) -> bool:
    return all(dgp[f"n_{s}_{t}"] >= MIN_CLASS
               for t in ("Q", "R") for s in ("pos", "neg"))


# --------------------------------------------------------------- clean nested
def _inner_folds(y):
    inner = StratifiedKFold(config.INNER_SPLITS, shuffle=True,
                            random_state=config.INNER_SEED)
    return list(inner.split(np.zeros(len(y)), y))


def _select_quantum(X_raw, y, c_grid):
    """Inner selection with preprocessing refit on every inner-train."""
    scores = np.zeros(len(c_grid))
    for itr, iva in _inner_folds(y):
        prep = Preprocessor().fit(X_raw[itr])
        A = prep.transform(X_raw[itr])
        B = prep.transform(X_raw[iva])
        S_A = states(A, feature_map)             # one cache per inner split
        K_tr = gram(S_A)
        K_va = gram(S_A, states(B, feature_map))
        for j, c in enumerate(c_grid):
            pred = SVC(kernel="precomputed", C=c).fit(K_tr, y[itr]).predict(K_va)
            scores[j] += accuracy_score(y[iva], pred)
    return c_grid[int(np.argmax(scores))]


def _score_quantum(X_raw, y, tr, va, c):
    prep = Preprocessor().fit(X_raw[tr])
    A = prep.transform(X_raw[tr])
    B = prep.transform(X_raw[va])
    S_A = states(A, feature_map)
    pred = SVC(kernel="precomputed", C=c).fit(
        gram(S_A), y[tr]).predict(gram(S_A, states(B, feature_map)))
    return accuracy_score(y[va], pred) * 100, pred


def _select_rbf_fixed(X_raw, y, gamma, c_grid):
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


def _score_rbf_fixed(X_raw, y, tr, va, gamma, c):
    prep = Preprocessor().fit(X_raw[tr])
    A = prep.transform(X_raw[tr])
    B = prep.transform(X_raw[va])
    pred = SVC(kernel="rbf", C=c, gamma=gamma).fit(A, y[tr]).predict(B)
    return accuracy_score(y[va], pred) * 100, pred


def _select_rbf_tuned(X_raw, y, grid):
    scores = np.zeros(len(grid))
    for itr, iva in _inner_folds(y):
        prep = Preprocessor().fit(X_raw[itr])
        A = prep.transform(X_raw[itr])
        B = prep.transform(X_raw[iva])
        for j, p in enumerate(grid):
            pred = SVC(kernel="rbf", **p).fit(A, y[itr]).predict(B)
            scores[j] += accuracy_score(y[iva], pred)
    return grid[int(np.argmax(scores))]


def _score_rbf_tuned(X_raw, y, tr, va, p):
    prep = Preprocessor().fit(X_raw[tr])
    A = prep.transform(X_raw[tr])
    B = prep.transform(X_raw[va])
    pred = SVC(kernel="rbf", **p).fit(A, y[tr]).predict(B)
    return accuracy_score(y[va], pred) * 100, pred


def _run_partition(X_raw, y, select, score, seed):
    """Outer 5-fold; return fold accuracies, picks and outer predictions."""
    outer = StratifiedKFold(config.N_SPLITS, shuffle=True, random_state=seed)
    folds, picks, preds, vas = [], [], [], []
    for tr, va in outer.split(X_raw, y):
        best = select(X_raw[tr], y[tr])
        acc, pred = score(X_raw, y, tr, va, best)
        folds.append(acc)
        picks.append(best)
        preds.append(pred)
        vas.append(va)
    return folds, picks, preds, vas


def _models():
    """(name, select, score) — three models per synthetic label."""
    return [
        ("QSVM (C only)",
         lambda X, y: _select_quantum(X, y, QUANTUM_C_GRID),
         lambda X, y, tr, va, c: _score_quantum(X, y, tr, va, c)),
        (f"RBF matched (gamma={MATCHED_GAMMA:.2f}, C only)",
         lambda X, y: _select_rbf_fixed(X, y, MATCHED_GAMMA, RBF_C_GRID),
         lambda X, y, tr, va, c: _score_rbf_fixed(X, y, tr, va, MATCHED_GAMMA, c)),
        ("RBF tuned (C,gamma)",
         lambda X, y: _select_rbf_tuned(X, y, rbf_grid()),
         _score_rbf_tuned),
    ]


def main():
    t0 = time.perf_counter()
    print(config.SEP)
    print("  POSITIVE CONTROL — SYNTHETIC LABELS FROM A PRE-REGISTERED KERNEL")
    print(config.SEP)

    X, y = data.load_raw()
    split = data.make_split(X, y)
    Xr = split.X_train_raw
    print(f"  145 train samples; holdout ({len(split.y_test)}) NOT used")
    print(f"  pre-registered alpha seed = {ALPHA_SEED}; matched RBF gamma = "
          f"{MATCHED_GAMMA}")

    dgp = make_synthetic_labels(Xr, ALPHA_SEED)
    if not _balance_ok(dgp):
        print(f"  !! balance rule failed at seed {ALPHA_SEED}: "
              f"y_Q {dgp['n_pos_Q']}/{dgp['n_neg_Q']}, "
              f"y_R {dgp['n_pos_R']}/{dgp['n_neg_R']} — using fallback "
              f"{ALPHA_SEED_FALLBACK} once, as pre-registered")
        dgp = make_synthetic_labels(Xr, ALPHA_SEED_FALLBACK)
        if not _balance_ok(dgp):
            raise RuntimeError("Balance rule still fails at the fallback seed; "
                               "cannot proceed without breaking pre-registration")
    print(f"  classes: y_Q {dgp['n_pos_Q']}+ / {dgp['n_neg_Q']}-; "
          f"y_R {dgp['n_pos_R']}+ / {dgp['n_neg_R']}-")
    print(f"  agreement y_Q vs y_R = {dgp['agreement']:.4f}; "
          f"CKA(K_Q, K_RBF1.30) = {dgp['cka_kernels']:.4f}")
    print("  NOTE: the two synthetic problems overlap heavily because the two "
          "kernels are themselves CKA-matched; contrast is expected to be small.")

    labels = [
        ("y_Q (quantum DGP)", dgp["y_Q"]),
        ("y_R (RBF1.30 DGP)", dgp["y_R"]),
    ]
    models = _models()

    rows, pred_rows = [], []
    for label_name, y_syn in labels:
        print(f"\n[{label_name}]  {int((y_syn == 1).sum())}+ / "
              f"{int((y_syn == -1).sum())}-")
        results = {}
        for name, select, score in models:
            t_model = time.perf_counter()
            per_seed, all_folds, all_picks = [], [], []
            for seed in SEEDS:
                folds, picks, preds, vas = _run_partition(
                    Xr, y_syn, select, score, seed)
                per_seed.append(float(np.mean(folds)))
                all_folds.extend(folds)
                all_picks.append(picks)
                for fold, (pred, va) in enumerate(zip(preds, vas)):
                    for idx, yt, yp in zip(va, y_syn[va], pred):
                        pred_rows.append({
                            "Label": label_name, "Model": name,
                            "Alpha seed": dgp["alpha_seed"],
                            "Seed": seed, "Fold": fold,
                            "Sample index (train)": int(idx),
                            "y_true": int(yt), "y_pred": int(yp),
                            "Correct": int(yt == yp),
                            "Selected params": str(picks[fold]),
                        })
                print(f"    {name:38s} seed={seed}  "
                      f"{per_seed[-1]:6.2f}  picks={picks}", flush=True)
                # Write predictions after every seed: a crash late in the run
                # still leaves the per-sample artifact on disk.
                pd.DataFrame(pred_rows).to_csv(
                    config.RESULTS_DIR / "positive_control_predictions.csv",
                    index=False)
            results[name] = {
                "per_seed": np.array(per_seed),
                "mean": float(np.mean(per_seed)),
                "sd": float(np.std(per_seed)),
                "folds": all_folds,
                "picks": all_picks,
                "sec": time.perf_counter() - t_model,
            }
            print(f"  => {name:38s} {results[name]['mean']:6.2f} "
                  f"± {results[name]['sd']:4.2f}  "
                  f"({results[name]['sec']:.1f}s)", flush=True)

        ref_name = f"RBF matched (gamma={MATCHED_GAMMA:.2f}, C only)"
        ref = results[ref_name]
        for name, *_ in models:
            r = results[name]
            delta = r["per_seed"] - ref["per_seed"]
            from scipy import stats
            p = (1.0 if name == ref_name else
                 float(stats.ttest_rel(r["per_seed"], ref["per_seed"]).pvalue))
            rows.append({
                "Label": label_name,
                "Model": name,
                "Mean across seeds (%)": round(r["mean"], 2),
                "SD across seeds (%)": round(r["sd"], 2),
                "Min (%)": round(float(r["per_seed"].min()), 2),
                "Max (%)": round(float(r["per_seed"].max()), 2),
                "Per-seed means": str(
                    [round(float(v), 2) for v in r["per_seed"]]),
                "Reference": f"RBF matched (gamma={MATCHED_GAMMA:.2f}, C only)",
                "Mean delta vs reference (pp)": round(float(delta.mean()), 2),
                "SD delta (pp)": round(float(delta.std()), 2),
                "Seeds delta > 0 (of 10)": int(np.sum(delta > 0)),
                "Paired t p (10 seeds)": round(p, 4),
                "Alpha seed": dgp["alpha_seed"],
                "n_y=+1": int((y_syn == 1).sum()),
                "n_y=-1": int((y_syn == -1).sum()),
                "Agreement y_Q vs y_R": round(dgp["agreement"], 4),
                "CKA(K_Q, K_RBF1.30)": round(dgp["cka_kernels"], 4),
            })

    out = pd.DataFrame(rows)
    out.to_csv(config.RESULTS_DIR / "positive_control_results.csv", index=False)
    pd.DataFrame(pred_rows).to_csv(
        config.RESULTS_DIR / "positive_control_predictions.csv", index=False)

    # ------------------------------------------------------------ verdict
    def get(label, model):
        hit = [r for r in rows if r["Label"] == label and r["Model"] == model]
        return hit[0]

    qm = f"QSVM (C only)"
    rm = f"RBF matched (gamma={MATCHED_GAMMA:.2f}, C only)"
    q_on_q, r_on_q = get("y_Q (quantum DGP)", qm), get("y_Q (quantum DGP)", rm)
    q_on_r, r_on_r = get("y_R (RBF1.30 DGP)", qm), get("y_R (RBF1.30 DGP)", rm)
    delta_q = q_on_q["Mean across seeds (%)"] - r_on_q["Mean across seeds (%)"]
    delta_r = q_on_r["Mean across seeds (%)"] - r_on_r["Mean across seeds (%)"]
    pos_q = q_on_q["Seeds delta > 0 (of 10)"]
    pos_r = q_on_r["Seeds delta > 0 (of 10)"]
    pass_q = (delta_q >= 1.0) and (pos_q >= 8)
    pass_r = (delta_r <= 0.0) and (pos_r <= 2)   # RBF ahead, i.e. delta<=0
    rev_q = (delta_q <= 0.0) and (pos_q <= 2)
    rev_r = (delta_r > 0.0) and (pos_r >= 8)
    if pass_q and pass_r:
        verdict = "PASS"
    elif rev_q and rev_r:
        verdict = "REVERSED"
    elif (delta_q <= 0.0 and pos_q <= 2 and delta_r <= 0.0 and pos_r <= 2):
        verdict = "FAIL — matched RBF ahead on BOTH synthetic problems"
    else:
        verdict = "PARITY / INCONCLUSIVE"

    print("\n" + config.SEP)
    print("  VERDICT (pre-registered rule)")
    print(config.SEP)
    print(f"  on y_Q: QSVM - matched RBF = {delta_q:+.2f} pp, "
          f"{pos_q}/10 seeds positive  (pass_q={pass_q})")
    print(f"  on y_R: QSVM - matched RBF = {delta_r:+.2f} pp, "
          f"{pos_r}/10 seeds positive  (RBF ahead if <= 0: {pass_r})")
    print(f"  => {verdict}")
    print(f"\n  Runtime: {time.perf_counter() - t0:.1f} s")
    print(f"Xong. Kết quả ghi vào {config.RESULTS_DIR}")


if __name__ == "__main__":
    main()
