"""1-NN / majority-class baselines and ROC-AUC on the same 10 partitions.

The paper reports accuracy and AUC on the holdout, but the 10-partition nested
table has no no-learning baseline and no AUC.  This module fills both gaps on
exactly the partitions used everywhere else (outer seeds 42..51, outer 5-fold,
inner 5-fold seed 7, 145 training samples; holdout untouched):

  * 1-NN and majority class        — accuracy, 6-PC angle-scaled features
  * QSVM (C only)                  — accuracy + ROC-AUC (decision_function)
  * RBF matched (gamma=1.30, C)    — accuracy + ROC-AUC
  * RBF tuned (C, gamma)           — accuracy + ROC-AUC

Protocol for the three SVM models is ``evaluation.nested_cv``: preprocessing fit
on outer-train, inner folds are submatrices of the outer-train kernel/features,
C (and gamma) selected on inner-validation, outer-validation scored once.  The
accuracy rows double as a replication check: they must reproduce
nested_repeats_results.csv (Quantum C only 76.76, RBF gamma=1.30 77.17,
RBF tuned 73.93) exactly.

Chạy:  python -m sonar_qsvm.baselines_10p
Xuất:  results/baselines_10p.csv
"""

import time
from collections import Counter

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC

from . import config, data
from .models import rbf_grid
from .preprocessing import Preprocessor
from .quantum_kernel import feature_map, gram, states

SEEDS = list(range(config.RANDOM_STATE, config.RANDOM_STATE + 10))
MATCHED_GAMMA = 1.30


# --------------------------------------------------------------- simple baselines
def _simple_partition(X_raw, y, seed):
    outer = StratifiedKFold(config.N_SPLITS, shuffle=True, random_state=seed)
    knn_acc, maj_acc = [], []
    for tr, va in outer.split(X_raw, y):
        prep = Preprocessor().fit(X_raw[tr])
        A = prep.transform(X_raw[tr])
        B = prep.transform(X_raw[va])
        pred = KNeighborsClassifier(n_neighbors=1).fit(A, y[tr]).predict(B)
        knn_acc.append(accuracy_score(y[va], pred) * 100)
        majority = Counter(y[tr].tolist()).most_common(1)[0][0]
        maj_acc.append(float(np.mean(y[va] == majority)) * 100)
    return knn_acc, maj_acc


# --------------------------------------------------------------- SVM models
def _nested_svm(X_raw, y, seed, kind, gamma=None, grid=None):
    """kind in {'quantum','rbf_fixed','rbf_tuned'}; returns fold acc and AUC."""
    outer = StratifiedKFold(config.N_SPLITS, shuffle=True, random_state=seed)
    inner = StratifiedKFold(config.INNER_SPLITS, shuffle=True,
                            random_state=config.INNER_SEED)
    accs, aucs = [], []
    for tr, va in outer.split(X_raw, y):
        prep = Preprocessor().fit(X_raw[tr])
        A = prep.transform(X_raw[tr])
        B = prep.transform(X_raw[va])
        yt, yv = y[tr], y[va]

        if kind == "quantum":
            c_grid = config.QUANTUM_C_GRID
            inner_data = []
            for itr, iva in inner.split(A, yt):
                S_it = states(A[itr], feature_map)
                inner_data.append((gram(S_it),
                                   gram(S_it, states(A[iva], feature_map)),
                                   itr, iva))
            best_score, best = -1.0, c_grid[0]
            for c in c_grid:
                m = float(np.mean([
                    accuracy_score(yt[iva], SVC(kernel="precomputed", C=c).fit(
                        K_tr, yt[itr]).predict(K_va))
                    for K_tr, K_va, itr, iva in inner_data]))
                if m > best_score:
                    best_score, best = m, c
            S_A = states(A, feature_map)
            clf = SVC(kernel="precomputed", C=best).fit(gram(S_A), yt)
            K_va = gram(S_A, states(B, feature_map))
            score = clf.decision_function(K_va)
            pred = clf.predict(K_va)
            picked = best

        elif kind == "rbf_fixed":
            c_grid = config.RBF_C_GRID
            best_score, best = -1.0, c_grid[0]
            for c in c_grid:
                m = float(np.mean([
                    accuracy_score(yt[iva], SVC(kernel="rbf", C=c,
                                                gamma=gamma).fit(
                        A[itr], yt[itr]).predict(A[iva]))
                    for itr, iva in inner.split(A, yt)]))
                if m > best_score:
                    best_score, best = m, c
            clf = SVC(kernel="rbf", C=best, gamma=gamma).fit(A, yt)
            score = clf.decision_function(B)
            pred = clf.predict(B)
            picked = best

        else:  # rbf_tuned
            grid_ = grid if grid is not None else rbf_grid()
            best_score, best = -1.0, grid_[0]
            for p in grid_:
                m = float(np.mean([
                    accuracy_score(yt[iva], SVC(kernel="rbf", **p).fit(
                        A[itr], yt[itr]).predict(A[iva]))
                    for itr, iva in inner.split(A, yt)]))
                if m > best_score:
                    best_score, best = m, p
            clf = SVC(kernel="rbf", **best).fit(A, yt)
            score = clf.decision_function(B)
            pred = clf.predict(B)
            picked = best

        accs.append(accuracy_score(yv, pred) * 100)
        aucs.append(roc_auc_score(yv, score))
    return accs, aucs


def _rows(name, features, protocol, per_seed_acc, per_seed_auc, note,
          source="computed here"):
    out = []
    for metric, vals in [("Accuracy (%)", per_seed_acc),
                         ("ROC-AUC", per_seed_auc)]:
        if vals is None:
            continue
        out.append({
            "Model": name, "Features": features, "Protocol": protocol,
            "Metric": metric,
            "Mean across seeds": round(float(np.mean(vals)), 4),
            "SD across seeds": round(float(np.std(vals)), 4),
            "Min": round(float(np.min(vals)), 4),
            "Max": round(float(np.max(vals)), 4),
            "Per-seed means": str([round(float(v), 2) for v in vals]),
            "Note": note, "Source": source,
        })
    return out


def main():
    t0 = time.perf_counter()
    print(config.SEP)
    print("  BASELINES 10 PARTITION — 1-NN, MAJORITY, AUC")
    print(config.SEP)
    X, y = data.load_raw()
    split = data.make_split(X, y)
    Xr, yr = split.X_train_raw, split.y_train
    print(f"  145 train samples; seeds {SEEDS[0]}..{SEEDS[-1]}; "
          f"holdout {len(split.y_test)} untouched")

    per_seed = {}
    for seed in SEEDS:
        knn, maj = _simple_partition(Xr, yr, seed)
        per_seed.setdefault("knn", []).append(float(np.mean(knn)))
        per_seed.setdefault("maj", []).append(float(np.mean(maj)))
        print(f"  seed={seed}  1-NN {per_seed['knn'][-1]:6.2f}  "
              f"majority {per_seed['maj'][-1]:6.2f}", flush=True)

    models = [
        ("QSVM (C only)", "quantum", None, "6-PC angle-scaled (quantum kernel)",
         "decision_function on precomputed kernel"),
        (f"RBF matched (gamma={MATCHED_GAMMA:.2f}, C only)", "rbf_fixed",
         MATCHED_GAMMA, "6-PC angle-scaled",
         f"fixed gamma={MATCHED_GAMMA:.2f}, C selected inner"),
        ("RBF tuned (C,gamma)", "rbf_tuned", None, "6-PC angle-scaled",
         "C,gamma selected inner"),
    ]
    for name, kind, gamma, feats, note in models:
        acc_seed, auc_seed = [], []
        for seed in SEEDS:
            accs, aucs = _nested_svm(Xr, yr, seed, kind, gamma=gamma)
            acc_seed.append(float(np.mean(accs)))
            auc_seed.append(float(np.mean(aucs)))
            print(f"  {name:36s} seed={seed}  acc {acc_seed[-1]:6.2f}  "
                  f"AUC {auc_seed[-1]:.4f}", flush=True)
        per_seed[name] = (acc_seed, auc_seed)
        print(f"  => {name:36s} acc {np.mean(acc_seed):6.2f} ± "
              f"{np.std(acc_seed):.2f}   AUC {np.mean(auc_seed):.4f} ± "
              f"{np.std(auc_seed):.4f}", flush=True)

    rows = []
    rows += _rows("1-NN (k=1, Euclidean)", "6-PC angle-scaled",
                  "outer 5-fold, preprocessing fit on outer-train",
                  per_seed["knn"], None,
                  "no hyperparameter selection")
    rows += _rows("Majority class (train prior)", "—",
                  "outer 5-fold",
                  per_seed["maj"], None,
                  "predicts the most frequent outer-train label")
    for name, kind, gamma, feats, note in models:
        acc_seed, auc_seed = per_seed[name]
        rows += _rows(name, feats,
                      "nested: outer 5-fold score, inner 5-fold (seed 7) "
                      "select; preprocessing fit on outer-train",
                      acc_seed, auc_seed, note)

    out = pd.DataFrame(rows)

    # Replication check against nested_repeats_results.csv.
    rep_path = config.RESULTS_READ_DIR / "nested_repeats_results.csv"
    checks = []
    if rep_path.exists():
        rep = pd.read_csv(rep_path)
        ref_map = {
            "QSVM (C only)": "Quantum (C only)",
            f"RBF matched (gamma={MATCHED_GAMMA:.2f}, C only)":
                "RBF C only gamma=1.30",
            "RBF tuned (C,gamma)": "RBF tuned (C,gamma)",
        }
        for name, ref_name in ref_map.items():
            hit = rep[rep["Model"] == ref_name]
            if len(hit):
                ref = float(hit.iloc[0]["Mean across seeds (%)"])
                got = float(out[(out["Model"] == name)
                                & (out["Metric"] == "Accuracy (%)")]
                            .iloc[0]["Mean across seeds"])
                checks.append((name, got, ref, got - ref))
    for name, got, ref, d in checks:
        print(f"  replicate {name:36s} {got:6.2f} vs {ref:6.2f}  "
              f"Δ {d:+.4f} pp")
    out.attrs["rep_checks"] = checks

    out.to_csv(config.RESULTS_DIR / "baselines_10p.csv", index=False)
    print(f"\n  Runtime: {time.perf_counter() - t0:.1f} s")
    print(f"Xong. Kết quả ghi vào {config.RESULTS_DIR}")


if __name__ == "__main__":
    main()
