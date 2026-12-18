"""Blocked CV with inner tuning — the fair blocked-CV check.

Reviewer issue. ``results/blocked_cv_sensitivity.csv`` scored the blocked folds
with hyperparameters selected by random CV on the full 145-sample training set
(e.g. RBF C=10, gamma=2.0). Every blocked-validation sample had already
influenced that selection through the random folds, and the blocked folds were
never allowed to choose their own configuration. The fixed-config blocked
numbers therefore confound "block structure" with "tuning done under a different
partition", and RBF gamma=2.0 may look worse than it should.

What this module does. The blocked folds are imported verbatim from
``blocked_cv_sensitivity`` (within each class, sort by original file order,
KFold(5, shuffle=False), concatenate the k-th block of each class). For every
blocked outer-training set we run the same inner 5-fold selection as the main
protocol: refit StandardScaler -> PCA(6) -> MinMax on each inner-train, select
hyperparameters on inner-validation, then refit the preprocessing on the full
blocked outer-train and score the blocked validation block. Models and full
grids: Quantum C-only, RBF (C, gamma), Polynomial (degree, C, gamma), Linear C.

For comparison the old fixed-config blocked results are recomputed from
``baseline_tuning_results.csv`` and asserted to reproduce
``blocked_cv_sensitivity.csv`` exactly. Those fixed rows are NOT the headline;
the nested rows are.

Baselines. Majority-class and 1-NN are evaluated on the same blocked folds,
with exact class counts for every fold, to verify the reviewer's suspicion that
a blocked fold is near-one-class.

This is a sensitivity / robustness check. It does not replace Protocol A and it
does not create a new holdout.

Run:  python -m sonar_qsvm.blocked_nested_cv
Out:  results/blocked_nested_results.csv
      results/blocked_nested_predictions.csv
      results/blocked_baselines.csv
"""

import ast
import time

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from . import config, data
from .blocked_cv_sensitivity import (_block_ranges, _blocked_folds,
                                     _cv_fixed, _fixed_models,
                                     _original_train_order)
from .inner_refit_sensitivity import (_score_quantum, _score_sklearn,
                                      _select_quantum, _select_sklearn)
from .models import linear_grid, poly_grid, rbf_grid
from .preprocessing import Preprocessor
from .quantum_kernel import gram, states

NEAR_ONE_CLASS = 0.20       # minority share below this => "near one-class"

NESTED_MODELS = [
    ("Quantum (C only)", "quantum"),
    ("RBF tuned (C,gamma)", "rbf"),
    ("Polynomial (d,C,gamma)", "poly"),
    ("Linear (C)", "linear"),
]

_KIND_OF_KERNEL = {"precomputed": "quantum", "rbf": "rbf",
                   "poly": "poly", "linear": "linear"}


def _grid(kind):
    if kind == "quantum":
        return [{"C": c} for c in config.QUANTUM_C_GRID]
    if kind == "rbf":
        return rbf_grid()
    if kind == "poly":
        return poly_grid()
    if kind == "linear":
        return linear_grid()
    raise ValueError(f"unknown model kind: {kind}")


def _select(kind, X_raw, y):
    """Inner 5-fold selection, preprocessing refit on each inner-train."""
    if kind == "quantum":
        return {"C": _select_quantum(X_raw, y, config.QUANTUM_C_GRID)}
    return _select_sklearn(X_raw, y, _grid(kind), kind)


def _predict(kind, X_raw, y, tr, va, params):
    """Fit preprocessing on the full outer-train and predict the outer-val."""
    prep = Preprocessor().fit(X_raw[tr])
    A = prep.transform(X_raw[tr])
    B = prep.transform(X_raw[va])
    if kind == "quantum":
        S_A = states(A)
        clf = SVC(kernel="precomputed", **params).fit(gram(S_A), y[tr])
        return clf.predict(gram(S_A, states(B)))
    clf = SVC(kernel=kind, **params).fit(A, y[tr])
    return clf.predict(B)


def _predict_fixed(kernel, params, X_raw, y, tr, va):
    return _predict(_KIND_OF_KERNEL[kernel], X_raw, y, tr, va, params)


def _label_name(v):
    return "M" if int(v) == 1 else "R"


def _check_folds(folds, y):
    """Hard failure if any fold lacks a class or the partition is malformed."""
    problems = []
    covered = []
    for k, (tr, va) in enumerate(folds):
        covered.append(va)
        for cls in (-1, 1):
            if not np.any(y[va] == cls):
                problems.append(f"fold {k} validation has no class {cls:+d}")
            if not np.any(y[tr] == cls):
                problems.append(f"fold {k} training has no class {cls:+d}")
        if np.intersect1d(tr, va).size:
            problems.append(f"fold {k} train/validation overlap")
    union = np.concatenate(covered)
    if len(union) != len(y) or len(np.unique(union)) != len(y):
        problems.append("validation folds do not cover every sample exactly once")
    if problems:
        raise RuntimeError("Blocked fold construction is invalid: "
                           + "; ".join(problems))


def _knn_predict(space, X_raw, y, tr, va):
    if space == "angle":
        prep = Preprocessor().fit(X_raw[tr])
        A = prep.transform(X_raw[tr])
        B = prep.transform(X_raw[va])
    else:  # raw standardised 60-D
        sc = StandardScaler().fit(X_raw[tr])
        A = sc.transform(X_raw[tr])
        B = sc.transform(X_raw[va])
    clf = KNeighborsClassifier(n_neighbors=1, metric="euclidean")
    return clf.fit(A, y[tr]).predict(B)


def _baseline_rows(X_raw, y, folds, orig):
    """Majority-class and 1-NN on the same blocked folds, plus class counts."""
    rows, pred_rows = [], []
    for k, (tr, va) in enumerate(folds):
        y_tr, y_va = y[tr], y[va]
        vals, counts = np.unique(y_tr, return_counts=True)
        majority = int(vals[int(np.argmax(counts))])
        maj_pred = np.full(len(va), majority, dtype=int)
        knn_angle = _knn_predict("angle", X_raw, y, tr, va)
        knn_raw = _knn_predict("raw", X_raw, y, tr, va)

        n_m, n_r = int((y_va == 1).sum()), int((y_va == -1).sum())
        minority = min(n_m, n_r)
        frac = minority / len(va)
        rows.append({
            "Fold": k,
            "N train": len(tr),
            "M train": int((y_tr == 1).sum()),
            "R train": int((y_tr == -1).sum()),
            "N validation": len(va),
            "M validation": n_m,
            "R validation": n_r,
            "Minority count (validation)": minority,
            "Minority fraction (validation)": round(frac, 4),
            "Near one-class (<20% minority)": "yes" if frac < NEAR_ONE_CLASS else "no",
            "One-class fold": "yes" if minority == 0 else "no",
            "Majority class": _label_name(majority),
            "Majority baseline (%)": round(
                float(accuracy_score(y_va, maj_pred) * 100), 2),
            "1-NN 6-PC angle (%)": round(
                float(accuracy_score(y_va, knn_angle) * 100), 2),
            "1-NN raw standardised 60-D (%)": round(
                float(accuracy_score(y_va, knn_raw) * 100), 2),
        })
        for name, pred in [
            ("Majority class", maj_pred),
            ("1-NN (6-PC angle)", knn_angle),
            ("1-NN (raw standardised 60-D)", knn_raw),
        ]:
            for pos, yt, yp in zip(va, y_va, pred):
                pred_rows.append({
                    "Fold": k, "Model": name, "Protocol": "Baseline",
                    "Validation position": int(pos),
                    "Original row index": int(orig[pos]),
                    "True label": _label_name(yt),
                    "Predicted label": _label_name(yp),
                    "Correct": bool(yt == yp),
                })
    return rows, pred_rows


def _summary_row(rows):
    out = {"Fold": "Mean over folds"}
    for col in ("N train", "M train", "R train", "Minority count (validation)",
                "Minority fraction (validation)", "Majority class"):
        out[col] = ""
    out["N validation"] = sum(int(r["N validation"]) for r in rows)
    out["M validation"] = sum(int(r["M validation"]) for r in rows)
    out["R validation"] = sum(int(r["R validation"]) for r in rows)
    out["Near one-class (<20% minority)"] = "no (all folds)"
    out["One-class fold"] = "no (all folds)"
    for col in ("Majority baseline (%)", "1-NN 6-PC angle (%)",
                "1-NN raw standardised 60-D (%)"):
        out[col] = round(float(np.mean([r[col] for r in rows])), 2)
    return out


def main():
    t_start = time.perf_counter()
    print(config.SEP)
    print("  BLOCKED NESTED CV — fair blocked check (inner tuning per fold)")
    print(config.SEP)

    X, y = data.load_raw()
    split = data.make_split(X, y)
    Xr, yr = split.X_train_raw, split.y_train
    orig = _original_train_order(X, y, split)
    folds = _blocked_folds(yr, orig)
    _check_folds(folds, yr)

    print(f"  {len(yr)} train samples ({int((yr == 1).sum())} M / "
          f"{int((yr == -1).sum())} R); blocked folds imported from "
          "blocked_cv_sensitivity (per-class KFold, no shuffle)")
    print("  Fold class counts (verification, not assumption):")
    for k, (tr, va) in enumerate(folds):
        print(f"    fold {k}: train n={len(tr):3d} "
              f"(M {int((yr[tr] == 1).sum()):2d} / R {int((yr[tr] == -1).sum()):2d})"
              f" | val n={len(va):2d} "
              f"(M {int((yr[va] == 1).sum()):2d} / R {int((yr[va] == -1).sum()):2d})"
              f" | {_block_ranges(va, yr, orig)}")
    min_minority = min(min(int((yr[va] == 1).sum()), int((yr[va] == -1).sum()))
                       for _, va in folds)
    min_frac = min_minority / min(len(va) for _, va in folds)
    any_near = any(min(int((yr[va] == 1).sum()), int((yr[va] == -1).sum()))
                   / len(va) < NEAR_ONE_CLASS for _, va in folds)
    print(f"  => every fold has both classes; minimum minority count = "
          f"{min_minority}, minimum minority share >= {min_frac:.3f}; "
          f"any fold near one-class (<{NEAR_ONE_CLASS:.0%})? "
          f"{'YES' if any_near else 'NO'}")

    # ------------------------------------------------------------ baselines
    base_rows, pred_rows = _baseline_rows(Xr, yr, folds, orig)
    base_rows.append(_summary_row(base_rows))
    print("\n  Baselines on the same blocked folds:")
    for r in base_rows:
        print(f"    fold {str(r['Fold']):4s}  majority {r['Majority baseline (%)']:6.2f}"
              f"   1-NN angle {r['1-NN 6-PC angle (%)']:6.2f}"
              f"   1-NN raw {r['1-NN raw standardised 60-D (%)']:6.2f}")

    # ------------------------------------------------------------ nested CV
    nested_records = []
    timings = {}
    print("\n  Nested (inner-tuned on each blocked outer-train) — HEADLINE:")
    for name, kind in NESTED_MODELS:
        t_model = time.perf_counter()
        accs, picks = [], []
        for k, (tr, va) in enumerate(folds):
            params = _select(kind, Xr[tr], yr[tr])
            pred = _predict(kind, Xr, yr, tr, va, params)
            acc = float(accuracy_score(yr[va], pred) * 100)
            # Cross-check against the exact scorer used by inner_refit_sensitivity
            # (the main protocol) — must agree to machine precision.
            if kind == "quantum":
                ref = _score_quantum(Xr, yr, tr, va, params["C"])
            else:
                ref = _score_sklearn(Xr, yr, tr, va, params, kind)
            if abs(acc - ref) > 1e-9:
                raise RuntimeError(
                    f"{name} fold {k}: prediction path {acc} != protocol {ref}")
            accs.append(acc)
            picks.append(params)
            for pos, yt, yp in zip(va, yr[va], pred):
                pred_rows.append({
                    "Fold": k, "Model": name,
                    "Protocol": "Nested (inner-tuned)",
                    "Validation position": int(pos),
                    "Original row index": int(orig[pos]),
                    "True label": _label_name(yt),
                    "Predicted label": _label_name(yp),
                    "Correct": bool(yt == yp),
                })
        nested_records.append({
            "Model": name, "kind": kind, "accs": accs, "picks": picks,
            "mean": float(np.mean(accs)), "sd": float(np.std(accs)),
        })
        timings[name] = time.perf_counter() - t_model
        print(f"    {name:26s} folds {[round(a, 2) for a in accs]}  "
              f"mean {np.mean(accs):6.2f}  sd {np.std(accs):4.2f}")
        print(f"      picks: {picks}")
        print(f"      inner selection + outer scoring: {timings[name]:.1f} s",
              flush=True)

    # ------------------------------------------------------------ fixed config
    fixed_records = []
    fixed_models = _fixed_models()
    print("\n  Fixed (random-CV config, NOT retuned) — old blocked headline:")
    for name, kernel, params in fixed_models:
        accs = _cv_fixed(Xr, yr, folds, kernel, params)
        for k, (tr, va) in enumerate(folds):
            pred = _predict_fixed(kernel, params, Xr, yr, tr, va)
            acc = float(accuracy_score(yr[va], pred) * 100)
            if abs(acc - accs[k]) > 1e-9:
                raise RuntimeError(
                    f"{name} fixed fold {k}: prediction path {acc} != "
                    f"_cv_fixed {accs[k]}")
            for pos, yt, yp in zip(va, yr[va], pred):
                pred_rows.append({
                    "Fold": k, "Model": name,
                    "Protocol": "Fixed (random-CV config)",
                    "Validation position": int(pos),
                    "Original row index": int(orig[pos]),
                    "True label": _label_name(yt),
                    "Predicted label": _label_name(yp),
                    "Correct": bool(yt == yp),
                })
        fixed_records.append({
            "Model": name, "kernel": kernel, "params": params, "accs": accs,
            "mean": float(np.mean(accs)), "sd": float(np.std(accs)),
        })
        print(f"    {name:26s} folds {[round(a, 2) for a in accs]}  "
              f"mean {np.mean(accs):6.2f}  sd {np.std(accs):4.2f}  "
              f"config {params}")

    # Sanity: fixed blocked numbers must reproduce blocked_cv_sensitivity.csv.
    old_path = config.RESULTS_DIR / "blocked_cv_sensitivity.csv"
    if old_path.exists():
        old = pd.read_csv(old_path)
        old_by_model = {r["Model"]: ast.literal_eval(r["Blocked per-fold (%)"])
                        for _, r in old.iterrows()}
        print("\n  SANITY CHECK: fixed blocked folds vs blocked_cv_sensitivity.csv")
        for rec in fixed_records:
            ref = old_by_model.get(rec["Model"])
            ours = [round(a, 2) for a in rec["accs"]]
            if ref is None:
                print(f"    {rec['Model']}: no row in old CSV, skipped")
            elif [round(float(a), 2) for a in ref] != ours:
                raise RuntimeError(
                    f"{rec['Model']}: fixed blocked folds changed: {ours} vs {ref}")
            else:
                print(f"    {rec['Model']:26s} {ours} = old CSV  OK")

    fixed_mean = {r["Model"]: r["mean"] for r in fixed_records}

    # ------------------------------------------------------------ write results
    result_rows = []
    for r in nested_records:
        result_rows.append({
            "Model": r["Model"],
            "Protocol": "Nested (inner-tuned on each blocked outer-train)",
            "Config": "tuned per fold",
            "Selected per fold": " | ".join(
                f"f{k}:{p}" for k, p in enumerate(r["picks"])),
            **{f"Fold {k} (%)": round(a, 2) for k, a in enumerate(r["accs"])},
            "Mean (%)": round(r["mean"], 2),
            "SD (%)": round(r["sd"], 2),
            "Delta vs fixed mean (pp)": round(r["mean"] - fixed_mean[r["Model"]], 2),
            "Note": "HEADLINE for the fair blocked comparison",
        })
    for r in fixed_records:
        result_rows.append({
            "Model": r["Model"],
            "Protocol": "Fixed (random-CV config, not retuned)",
            "Config": str(r["params"]),
            "Selected per fold": "",
            **{f"Fold {k} (%)": round(a, 2) for k, a in enumerate(r["accs"])},
            "Mean (%)": round(r["mean"], 2),
            "SD (%)": round(r["sd"], 2),
            "Delta vs fixed mean (pp)": "",
            "Note": "old blocked headline; hyperparameters selected by random CV",
        })
    res = pd.DataFrame(result_rows)
    res.to_csv(config.RESULTS_DIR / "blocked_nested_results.csv", index=False)
    pd.DataFrame(pred_rows).to_csv(
        config.RESULTS_DIR / "blocked_nested_predictions.csv", index=False)
    pd.DataFrame(base_rows).to_csv(
        config.RESULTS_DIR / "blocked_baselines.csv", index=False)

    # ------------------------------------------------------------ console verdict
    print("\n" + config.SEP)
    print("  FAIR BLOCKED CHECK: nested (headline) vs fixed (old headline)")
    print(config.SEP)
    print(f"  Majority-class baseline mean: "
          f"{base_rows[-1]['Majority baseline (%)']:.2f}%")
    for nr, fr in zip(nested_records, fixed_records):
        print(f"  {nr['Model']:26s} nested {nr['mean']:6.2f} ± {nr['sd']:4.2f}  "
              f"fixed {fr['mean']:6.2f} ± {fr['sd']:4.2f}  "
              f"delta {nr['mean'] - fr['mean']:+6.2f} pp")
    print("\n  Fixed-config rows are shown only for comparison; the nested rows "
          "are the fair blocked numbers.")
    print("  This remains a sensitivity check, not a replacement for Protocol A.")

    total = time.perf_counter() - t_start
    print(config.SEP)
    print("  RUNTIME")
    print(config.SEP)
    for name, sec in timings.items():
        print(f"  nested {name:26s} {sec:8.1f} s")
    print(f"  {'TOTAL':33s} {total:8.1f} s")
    print(f"\nXong. Kết quả ghi vào {config.RESULTS_DIR}")


if __name__ == "__main__":
    main()
