"""Positive control v2: simpler synthetic targets and an oracle ceiling.

Exploratory follow-up to ``positive_control.py``, written after the original
positive control failed its quantum arm.  The original labels were one random
kernel-ridge function with 145 coefficients (one per training sample).  That
target has ~145 degrees of freedom and lives in the full RKHS; under the clean
protocol the label-defining Gram is refit (CKA full-vs-refit ~0.87), so the
target may be harder than intended for the kernel that generated it.  This
module builds lower-dimensional targets and verifies an oracle ceiling on the
exact Gram used to generate each label vector before any CV number is trusted.

The targets below are defined AFTER the exploratory phase.  They are NOT
pre-registered; no target or model is selected on a holdout.  All labels are
synthetic, all evaluation uses only the 145 training samples, and the 63-sample
holdout is never touched.

Targets
-------
1. y_Q, y_R (reference rows).  The existing labels from
   ``positive_control.make_synthetic_labels(X_train_raw, seed=2024)``: one
   145-dimensional alpha ~ N(0, I), f = K alpha, f centred by its mean,
   y = sign(f - median(f)), for K_Q and K_RBF1.30 respectively.  The labels are
   cross-checked against ``results/positive_control_predictions.csv``.

2. Top-k eigen targets, k in {1, 3, 5, 10}.  Eigendecompose the 145x145 Gram
   used for the DGP (K_Q or K_RBF1.30, preprocessing fitted on all 145), sort
   eigenvalues descending, take V[:, :k], draw a ~ N(0, I_k) with seed
   7100 + k (the same coefficient seed is shared by the Q and RBF version of a
   given k, so the only change is the kernel), form v = V[:, :k] @ a, and set
   y = +1 where v > median(v), else -1 (the same convention as
   positive_control.py).  The label function then depends on at most k kernel
   directions instead of 145.

3. Center targets (optional, on by default), m in {5, 10}.  KMeans
   (n_clusters=m, n_init=10, random_state=2025) on the 6-D angle features; each
   cluster contributes the training sample nearest to its centroid (clusters
   are processed from largest to smallest, and a duplicate nearest sample is
   replaced by the next nearest unused sample, so exactly m distinct training
   samples are used as centers).  Draw a ~ N(0, I_m) with seed 8000 + m (shared
   by Q and RBF), form v = K[:, centers] @ a, and split at the median exactly
   as above.  These are kernel-ridge functions with only 5 or 10 non-zero
   coefficients.

Every target is checked to have 145 labels in {-1, +1} with at least 40 samples
in each class.

Oracle ceiling (first gate)
---------------------------
For every target, SVC(kernel='precomputed', C=1e6) is trained on all 145
samples with the SAME Gram that generated the labels (preprocessing fitted on
all 145; no refit, no cross-validation) and scored on those same 145 samples.
If any oracle accuracy is below 95 %, the run aborts before computing any CV
number: a failure there is a construction bug, not an evaluation result.

Evaluation modes
----------------
Fixed prep (P1 diagnostic): ``Preprocessor()`` is fitted once on all 145 and
transformed; the same 6-D angles (and therefore the same Gram) are used for
every outer and inner fold.  C (and gamma for the tuned RBF) is selected on an
inner 5-fold and scored on an outer 5-fold.

P2 refit (clean protocol): identical to ``clean_protocol.py``.  For each inner
split, preprocessing is refitted on the inner-train, the inner-validation is
transformed with that fit, and the hyperparameter is selected; then
preprocessing is refitted on the outer-train, the selected model is trained,
and the outer-validation is scored.  Quantum state vectors are recomputed per
split with the analytical backend of clean_protocol.py (checked against
PennyLane at start-up).

Models: QSVM (C only), matched RBF (gamma=1.30, C only), RBF tuned (C, gamma),
and 1-NN (Euclidean) on the same features.  The quantum C grid, the RBF C grid
and the RBF (C, gamma) grid are the project grids in ``config.py``.

Partitions and interval
-----------------------
5-fold stratified outer CV, seeds 42..51 (10 partitions); inner 5-fold with
seed 7.  Accuracy is the mean over the 5 outer folds of a partition; Mean/SD
in the table are over the 10 partition means (population SD, as elsewhere in
the project).  Delta = QSVM - matched RBF.  The 95 % interval is a paired
percentile bootstrap over the 10 partition pairs (10,000 resamples, seed
20261217).  This interval describes partition/fold noise only; it is not a
data-sampling interval over the 145 samples.

Chay:  python -m sonar_qsvm.positive_control_v2
Xuat:  results/positive_control_v2.csv
       results/positive_control_v2_summary.md
       results/positive_control_v2_predictions.csv
"""

import argparse
import ast
import time

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import accuracy_score
from sklearn.model_selection import StratifiedKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC

from . import config, data
from .clean_protocol import (_check_state_backend, _score_quantum,
                             _score_sklearn, _select_quantum, _select_sklearn,
                             _states)
from .models import rbf_grid
from .positive_control import ALPHA_SEED, MATCHED_GAMMA, make_synthetic_labels
from .preprocessing import Preprocessor
from .quantum_kernel import feature_map, gram

SEEDS = list(range(config.RANDOM_STATE, config.RANDOM_STATE + 10))
N_BOOT = 10_000
BOOTSTRAP_SEED = 20261217
ORACLE_C = 1e6
ORACLE_MIN_PCT = 95.0
MIN_CLASS = 40

EIGEN_KS = (1, 3, 5, 10)
EIGEN_SEED_BASE = 7100          # coefficient seed = 7100 + k
CENTER_MS = (5, 10)
CENTER_SEED_BASE = 8000         # coefficient seed = 8000 + m
KMEANS_SEED = 2025

QUANTUM_C_LIST = list(config.QUANTUM_C_GRID)
RBF_FIXED_GRID = [{"C": c, "gamma": MATCHED_GAMMA}
                  for c in config.RBF_C_GRID]
RBF_TUNED_GRID = rbf_grid()

MODEL_Q = "QSVM (C only)"
MODEL_R = f"RBF matched (gamma={MATCHED_GAMMA:.2f}, C only)"
MODEL_T = "RBF tuned (C,gamma)"
MODEL_K = "1-NN (Euclidean)"
MODELS = (MODEL_Q, MODEL_R, MODEL_T, MODEL_K)

MODE_FIXED = "Fixed prep"
MODE_P2 = "P2 refit"
NA_TEXT = "not applicable"

RESULTS_PATH = config.RESULTS_DIR / "positive_control_v2.csv"
SUMMARY_PATH = config.RESULTS_DIR / "positive_control_v2_summary.md"
PRED_PATH = config.RESULTS_DIR / "positive_control_v2_predictions.csv"
OLD_PRED_PATH = config.RESULTS_DIR / "positive_control_predictions.csv"
OLD_RESULTS_PATH = config.RESULTS_DIR / "positive_control_results.csv"

COLUMNS = ["Target", "Mode", "Model", "Mean", "SD", "Delta vs matched",
           "CI low", "CI high", "Seeds Q>RBF", "Oracle train acc", "Note"]


# --------------------------------------------------------------- targets
def _median_labels(v):
    """Same split convention as positive_control.py: median sample -> -1."""
    v = np.asarray(v, dtype=float)
    med = float(np.median(v))
    return np.where(v > med, 1, -1).astype(int), med


def _topk_labels(K, k, seed):
    """Top-k eigenvectors of K, random coefficients, median split."""
    K = (np.asarray(K, dtype=float) + np.asarray(K, dtype=float).T) / 2.0
    evals, evecs = np.linalg.eigh(K)
    order = np.argsort(evals)[::-1]
    V = evecs[:, order]
    a = np.random.default_rng(seed).standard_normal(k)
    v = V[:, :k] @ a
    y, med = _median_labels(v)
    return y, {
        "coef_seed": int(seed), "a": a, "v": v, "median": med,
        "top_eigenvalues": evals[order][:k],
        "v_sd": float(v.std()), "v_range": float(v.max() - v.min()),
    }


def _center_indices(A, m):
    """m distinct training samples: nearest sample to each KMeans centroid."""
    km = KMeans(n_clusters=m, n_init=10, random_state=KMEANS_SEED).fit(A)
    dist = np.linalg.norm(A[:, None, :] - km.cluster_centers_[None, :, :],
                          axis=2)
    sizes = np.bincount(km.labels_, minlength=m)
    used, centers = set(), []
    for c in np.argsort(-sizes, kind="stable"):
        for idx in np.argsort(dist[:, c], kind="stable"):
            idx = int(idx)
            if idx not in used:
                used.add(idx)
                centers.append(idx)
                break
    if len(centers) != m:
        raise RuntimeError(f"KMeans center selection returned {len(centers)} "
                           f"of {m} distinct samples")
    return sorted(centers)


def _center_labels(K, centers, m):
    seed = CENTER_SEED_BASE + m
    a = np.random.default_rng(seed).standard_normal(m)
    v = np.asarray(K)[:, centers] @ a
    y, med = _median_labels(v)
    return y, {"coef_seed": int(seed), "a": a, "v": v, "median": med,
               "centers": list(centers),
               "v_sd": float(v.std()), "v_range": float(v.max() - v.min())}


def _counts(y):
    return int((y == 1).sum()), int((y == -1).sum())


def build_targets(X_raw, include_centers=True):
    """All synthetic target vectors plus the DGP Gram matrices."""
    dgp = make_synthetic_labels(X_raw, ALPHA_SEED)
    A, Kq, Kr = dgp["A"], dgp["K_q"], dgp["K_r"]
    targets = []

    def add(name, arm, family, y, gen_K, detail, meta):
        pos, neg = _counts(y)
        targets.append({
            "name": name, "arm": arm, "family": family,
            "y": np.asarray(y, dtype=int), "gen_K": gen_K,
            "detail": detail, "meta": meta, "n_pos": pos, "n_neg": neg,
        })

    add("y_Q (reference)", "Q", "reference", dgp["y_Q"], Kq,
        f"existing positive control: 145-dim alpha seed {ALPHA_SEED}, "
        f"labels = sign(K_Q alpha - median)",
        {"alpha_seed": ALPHA_SEED, "agreement_with_R": dgp["agreement"],
         "cka_KQ_KR": dgp["cka_kernels"]})
    add("y_R (reference)", "R", "reference", dgp["y_R"], Kr,
        f"existing positive control: 145-dim alpha seed {ALPHA_SEED}, "
        f"labels = sign(K_RBF1.30 alpha - median)",
        {"alpha_seed": ALPHA_SEED, "agreement_with_Q": dgp["agreement"],
         "cka_KQ_KR": dgp["cka_kernels"]})

    for k in EIGEN_KS:
        yq, mq = _topk_labels(Kq, k, EIGEN_SEED_BASE + k)
        yr, mr = _topk_labels(Kr, k, EIGEN_SEED_BASE + k)
        add(f"top{k}_Q", "Q", "top-k eigen", yq, Kq,
            f"labels = sign(V[:, :k] a - median), V from K_Q, k={k}, "
            f"a ~ N(0,I_{k}) seed {mq['coef_seed']}",
            mq)
        add(f"top{k}_R", "R", "top-k eigen", yr, Kr,
            f"labels = sign(V[:, :k] a - median), V from K_RBF1.30, k={k}, "
            f"a ~ N(0,I_{k}) seed {mr['coef_seed']}",
            mr)

    if include_centers:
        for m in CENTER_MS:
            centers = _center_indices(A, m)
            yq, mq = _center_labels(Kq, centers, m)
            yr, mr = _center_labels(Kr, centers, m)
            add(f"centers{m}_Q", "Q", "centers", yq, Kq,
                f"labels = sign(K_Q[:, centers] a - median), m={m} KMeans "
                f"centers (seed {KMEANS_SEED}), a ~ N(0,I_{m}) seed "
                f"{mq['coef_seed']}",
                mq)
            add(f"centers{m}_R", "R", "centers", yr, Kr,
                f"labels = sign(K_RBF1.30[:, centers] a - median), m={m} "
                f"KMeans centers (seed {KMEANS_SEED}), a ~ N(0,I_{m}) seed "
                f"{mr['coef_seed']}",
                mr)

    for t in targets:
        if t["n_pos"] + t["n_neg"] != len(X_raw):
            raise RuntimeError(f"{t['name']}: wrong number of labels")
        if not np.all(np.isin(t["y"], (-1, 1))):
            raise RuntimeError(f"{t['name']}: labels outside {{-1,+1}}")
        if t["n_pos"] < MIN_CLASS or t["n_neg"] < MIN_CLASS:
            raise RuntimeError(
                f"{t['name']}: balance rule failed "
                f"({t['n_pos']}+ / {t['n_neg']}-)")
    return targets, dgp


def check_reference_labels(targets):
    """Cross-check y_Q/y_R against the stored positive-control predictions."""
    if not OLD_PRED_PATH.exists():
        return "old predictions CSV missing; reference-label check skipped"
    old = pd.read_csv(OLD_PRED_PATH)
    out = []
    for label, name in (("y_Q (quantum DGP)", "y_Q (reference)"),
                        ("y_R (RBF1.30 DGP)", "y_R (reference)")):
        g = (old[old["Label"] == label]
             .drop_duplicates("Sample index (train)")
             .sort_values("Sample index (train)"))
        t = [x for x in targets if x["name"] == name][0]
        if len(g) != len(t["y"]):
            raise RuntimeError(f"{name}: stored predictions have {len(g)} rows")
        if not np.array_equal(g["y_true"].values.astype(int), t["y"]):
            raise RuntimeError(f"{name}: labels differ from the stored "
                               f"positive-control predictions")
        out.append(name)
    return "y_Q/y_R labels match results/positive_control_predictions.csv"


# --------------------------------------------------------------- oracle
def oracle_accuracy(K, y):
    clf = SVC(kernel="precomputed", C=ORACLE_C).fit(K, y)
    pred = clf.predict(K)
    return float(accuracy_score(y, pred) * 100.0), clf.n_support_.tolist()


# --------------------------------------------------------------- fixed mode
def _inner_local(y_tr):
    inner = StratifiedKFold(config.INNER_SPLITS, shuffle=True,
                            random_state=config.INNER_SEED)
    return list(inner.split(np.zeros(len(y_tr)), y_tr))


def _select_prepared_quantum(K_tr, y_tr, c_grid):
    folds = _inner_local(y_tr)
    scores = np.zeros(len(c_grid))
    for j, c in enumerate(c_grid):
        for itr, iva in folds:
            pred = SVC(kernel="precomputed", C=c).fit(
                K_tr[np.ix_(itr, itr)], y_tr[itr]).predict(
                K_tr[np.ix_(iva, itr)])
            scores[j] += accuracy_score(y_tr[iva], pred)
    best = int(np.argmax(scores))
    return {"C": float(c_grid[best])}, float(scores[best] / len(folds))


def _score_prepared_quantum(K_tr, K_va, y_tr, y_va, params):
    pred = SVC(kernel="precomputed", C=params["C"]).fit(
        K_tr, y_tr).predict(K_va)
    return float(accuracy_score(y_va, pred) * 100.0), pred


def _select_prepared_sklearn(A_tr, y_tr, grid, kernel):
    folds = _inner_local(y_tr)
    scores = np.zeros(len(grid))
    for j, params in enumerate(grid):
        for itr, iva in folds:
            pred = SVC(kernel=kernel, **params).fit(
                A_tr[itr], y_tr[itr]).predict(A_tr[iva])
            scores[j] += accuracy_score(y_tr[iva], pred)
    best = int(np.argmax(scores))
    return dict(grid[best]), float(scores[best] / len(folds))


def _score_prepared_sklearn(A_tr, A_va, y_tr, y_va, params, kernel):
    pred = SVC(kernel=kernel, **params).fit(A_tr, y_tr).predict(A_va)
    return float(accuracy_score(y_va, pred) * 100.0), pred


def _run_fixed_fold(Kq, A, y, tr, va, model):
    if model == MODEL_Q:
        K_tr = Kq[np.ix_(tr, tr)]
        K_va = Kq[np.ix_(va, tr)]
        best, _ = _select_prepared_quantum(K_tr, y[tr], QUANTUM_C_LIST)
        acc, pred = _score_prepared_quantum(K_tr, K_va, y[tr], y[va], best)
    elif model in (MODEL_R, MODEL_T):
        grid = RBF_FIXED_GRID if model == MODEL_R else RBF_TUNED_GRID
        best, _ = _select_prepared_sklearn(A[tr], y[tr], grid, "rbf")
        acc, pred = _score_prepared_sklearn(
            A[tr], A[va], y[tr], y[va], best, "rbf")
    else:
        pred = KNeighborsClassifier(
            n_neighbors=1, metric="euclidean").fit(
            A[tr], y[tr]).predict(A[va])
        acc = float(accuracy_score(y[va], pred) * 100.0)
        best = {"n_neighbors": 1}
    return acc, pred, best


# --------------------------------------------------------------- P2 refit
def _run_p2_fold(X_raw, y, tr, va, model):
    if model == MODEL_Q:
        best, _ = _select_quantum(X_raw[tr], y[tr], QUANTUM_C_LIST,
                                  feature_map)
        acc, pred = _score_quantum(X_raw, y, tr, va, best, feature_map)
    elif model in (MODEL_R, MODEL_T):
        grid = RBF_FIXED_GRID if model == MODEL_R else RBF_TUNED_GRID
        best, _ = _select_sklearn(X_raw[tr], y[tr], grid, "rbf")
        acc, pred = _score_sklearn(X_raw, y, tr, va, best, "rbf")
    else:
        prep = Preprocessor().fit(X_raw[tr])
        A = prep.transform(X_raw[tr])
        B = prep.transform(X_raw[va])
        pred = KNeighborsClassifier(
            n_neighbors=1, metric="euclidean").fit(A, y[tr]).predict(B)
        acc = float(accuracy_score(y[va], pred) * 100.0)
        best = {"n_neighbors": 1}
    return acc, pred, best


# --------------------------------------------------------------- evaluation
def _run_partition(seed, target, mode, model, X_raw, Kq, A):
    y = target["y"]
    outer = StratifiedKFold(config.N_SPLITS, shuffle=True, random_state=seed)
    fold_accs, fold_picks, pred_rows = [], [], []
    for fold, (tr, va) in enumerate(outer.split(np.zeros((len(y), 1)), y)):
        if mode == MODE_FIXED:
            acc, pred, best = _run_fixed_fold(Kq, A, y, tr, va, model)
        else:
            acc, pred, best = _run_p2_fold(X_raw, y, tr, va, model)
        fold_accs.append(acc)
        fold_picks.append(str(best))
        for i, idx in enumerate(va):
            yt, yp = int(y[idx]), int(pred[i])
            pred_rows.append({
                "Target": target["name"], "Mode": mode, "Model": model,
                "Seed": int(seed), "Fold": int(fold),
                "Sample index (train)": int(idx),
                "y_true": yt, "y_pred": yp, "Correct": int(yt == yp),
                "Selected params": str(best),
            })
    return fold_accs, fold_picks, pred_rows


def _append_predictions(rows, first):
    pd.DataFrame(rows).to_csv(PRED_PATH, mode="w" if first else "a",
                              header=first, index=False, encoding="utf-8")


def _bootstrap_ci(diffs, boot_idx):
    boot = diffs[boot_idx].mean(axis=1)
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return float(lo), float(hi)


def _note_for(target, model, mode):
    base = target["detail"]
    if model == MODEL_Q:
        tail = ("delta = QSVM - matched RBF; CI = paired percentile bootstrap "
                "over the 10 partition means (10,000 resamples, seed "
                f"{BOOTSTRAP_SEED}); fold-split noise only, not data sampling")
    elif model == MODEL_R:
        tail = "reference model; delta = 0 by definition"
    else:
        tail = "secondary model; accuracy only (delta Q-matched is on the QSVM row)"
    return f"{base}; {tail}"


def _stats_row(target, mode, model, per_seed, oracle_pct):
    return {
        "Target": target["name"], "Mode": mode, "Model": model,
        "Mean": round(float(np.mean(per_seed)), 2),
        "SD": round(float(np.std(per_seed)), 2),
    }


def main():
    parser = argparse.ArgumentParser(
        description="Positive control v2: simpler targets + oracle ceiling.")
    parser.add_argument("--no-centers", action="store_true",
                        help="skip the optional 5/10-center targets")
    parser.add_argument("--oracle-only", action="store_true",
                        help="build targets and run the oracle gate only")
    parser.add_argument("--only-target", action="append", default=None,
                        help="restrict the CV run to these target names "
                             "(repeatable; debug use)")
    args = parser.parse_args()

    t_total = time.perf_counter()
    print(config.SEP)
    print("  POSITIVE CONTROL V2 - SIMPLER TARGETS + ORACLE CEILING")
    print(config.SEP)

    X, y = data.load_raw()
    split = data.make_split(X, y)
    Xr = split.X_train_raw
    print(f"  145 train samples; holdout ({len(split.y_test)}) NOT used; "
          f"6-PC preprocessing")
    print(f"  targets are exploratory (defined after the first run), "
          f"NOT pre-registered")
    print(f"  modes: fixed prep and P2 refit; models: QSVM / matched RBF / "
          f"RBF tuned / 1-NN")

    _check_state_backend()
    targets, dgp = build_targets(Xr, include_centers=not args.no_centers)
    A, Kq, Kr = dgp["A"], dgp["K_q"], dgp["K_r"]

    # Fast analytical states must reproduce the DGP Gram exactly.
    Kq_fast = gram(_states(A, feature_map))
    gram_diff = float(np.max(np.abs(Kq_fast - Kq)))
    if gram_diff > 1e-9:
        raise RuntimeError(f"fast-state Gram differs from the DGP Gram "
                           f"(max abs diff {gram_diff:.2e})")
    print(f"  DGP Gram check: fast analytical states vs label-generation "
          f"Gram max|diff| = {gram_diff:.1e}")
    print("  " + check_reference_labels(targets))

    if args.only_target:
        keep = set(args.only_target)
        targets = [t for t in targets if t["name"] in keep]
        if not targets:
            raise SystemExit("--only-target matched no target")

    print("\n" + config.SEP)
    print("  ORACLE CEILING (C=1e6, same full-145 Gram that generated labels)")
    print(config.SEP)
    print(f"  {'Target':22s} {'arm':3s} {'n+':>3s} {'n-':>3s} "
          f"{'oracle (%)':>10s}  n_SV")
    oracle = {}
    failed = []
    for t in targets:
        acc, nsv = oracle_accuracy(t["gen_K"], t["y"])
        oracle[t["name"]] = acc
        print(f"  {t['name']:22s} {t['arm']:3s} {t['n_pos']:3d} "
              f"{t['n_neg']:3d} {acc:10.2f}  {nsv}")
        if acc < ORACLE_MIN_PCT:
            failed.append((t["name"], acc))
    if failed:
        raise RuntimeError(
            "Oracle ceiling failed (<95%): "
            + ", ".join(f"{n} {a:.2f}%" for n, a in failed)
            + " - construction bug; CV not run.")
    print(f"  all {len(targets)} oracle accuracies >= {ORACLE_MIN_PCT:.0f}% "
          f"(min {min(oracle.values()):.2f}%) - gate passed")

    if args.oracle_only:
        print(f"\n  --oracle-only: stopping. "
              f"Runtime {time.perf_counter() - t_total:.1f} s")
        return

    # ------------------------------------------------------------- CV run
    if RESULTS_PATH.exists():
        RESULTS_PATH.unlink()
    if SUMMARY_PATH.exists():
        SUMMARY_PATH.unlink()
    if PRED_PATH.exists():
        PRED_PATH.unlink()

    boot_rng = np.random.default_rng(BOOTSTRAP_SEED)
    boot_idx = boot_rng.integers(0, len(SEEDS), size=(N_BOOT, len(SEEDS)))

    accs = {}
    result_rows = []
    pred_first = True
    target_names_all = [t["name"] for t in targets]

    for ti, target in enumerate(targets, 1):
        for mode in (MODE_FIXED, MODE_P2):
            t_mode = time.perf_counter()
            print(f"\n[{ti}/{len(targets)}] {target['name']}  |  {mode}  "
                  f"({target['n_pos']}+ / {target['n_neg']}-)")
            pred_rows = []
            for model in MODELS:
                per_seed, all_picks = [], []
                for seed in SEEDS:
                    folds, picks, rows = _run_partition(
                        seed, target, mode, model, Xr, Kq, A)
                    if len(folds) != config.N_SPLITS:
                        raise RuntimeError(
                            f"{target['name']} {mode} {model} seed={seed}: "
                            f"{len(folds)} outer folds")
                    per_seed.append(float(np.mean(folds)))
                    all_picks.append(picks)
                    pred_rows.extend(rows)
                per_seed = np.asarray(per_seed, dtype=float)
                if per_seed.shape != (len(SEEDS),) or not np.all(
                        np.isfinite(per_seed)):
                    raise RuntimeError(
                        f"{target['name']} {mode} {model}: bad per-seed array")
                accs[(target["name"], mode, model)] = per_seed
                line = (f"  {model:38s} {np.mean(per_seed):6.2f} "
                        f"+/- {np.std(per_seed):4.2f}")
                ref_key = (target["name"], mode, MODEL_R)
                if model != MODEL_R and ref_key in accs:
                    line += (f"  ({np.mean(per_seed) - np.mean(accs[ref_key]):+5.2f}"
                             f" vs matched)")
                print(line, flush=True)
            _append_predictions(pred_rows, first=pred_first)
            pred_first = False

            q = accs[(target["name"], mode, MODEL_Q)]
            r = accs[(target["name"], mode, MODEL_R)]
            diffs = q - r
            delta = float(np.mean(diffs))
            lo, hi = _bootstrap_ci(diffs, boot_idx)
            seeds_pos = int(np.sum(diffs > 0))

            for model in MODELS:
                per_seed = accs[(target["name"], mode, model)]
                row = _stats_row(target, mode, model, per_seed,
                                 oracle[target["name"]])
                if model == MODEL_Q:
                    row["Delta vs matched"] = round(delta, 2)
                    row["CI low"] = round(lo, 2)
                    row["CI high"] = round(hi, 2)
                    row["Seeds Q>RBF"] = seeds_pos
                elif model == MODEL_R:
                    row["Delta vs matched"] = 0.0
                    row["CI low"] = 0.0
                    row["CI high"] = 0.0
                    row["Seeds Q>RBF"] = NA_TEXT
                else:
                    row["Delta vs matched"] = NA_TEXT
                    row["CI low"] = NA_TEXT
                    row["CI high"] = NA_TEXT
                    row["Seeds Q>RBF"] = NA_TEXT
                row["Oracle train acc"] = round(oracle[target["name"]], 2)
                row["Note"] = _note_for(target, model, mode)
                result_rows.append(row)

            out = pd.DataFrame(result_rows, columns=COLUMNS)
            out.to_csv(RESULTS_PATH, index=False, encoding="utf-8")
            print(f"  delta Q-matched = {delta:+5.2f} pp  CI [{lo:+5.2f}, "
                  f"{hi:+5.2f}]  seeds Q>R = {seeds_pos}/10  "
                  f"({time.perf_counter() - t_mode:.1f}s)", flush=True)

    # ------------------------------------------------------------- checks
    df = pd.DataFrame(result_rows, columns=COLUMNS)
    expected_rows = len(targets) * 2 * len(MODELS)
    if len(df) != expected_rows:
        raise RuntimeError(f"expected {expected_rows} rows, got {len(df)}")
    if df.isna().sum().sum() != 0:
        raise RuntimeError("results table contains NaN cells")
    back = pd.read_csv(RESULTS_PATH)
    if back.columns.tolist() != COLUMNS:
        raise RuntimeError(f"CSV header mismatch: {back.columns.tolist()}")
    if back.isna().sum().sum() != 0 or len(back) != expected_rows:
        raise RuntimeError(
            f"results CSV read-back failed: {len(back)} rows, "
            f"{int(back.isna().sum().sum())} NaN cells")
    for (tname, mode, model), g in df.groupby(["Target", "Mode", "Model"]):
        if len(g) != 1:
            raise RuntimeError(f"duplicate row for {tname} {mode} {model}")
        if not np.isfinite(accs[(tname, mode, model)]).all():
            raise RuntimeError(f"non-finite accuracy for {tname} {mode} {model}")
        if len(accs[(tname, mode, model)]) != len(SEEDS):
            raise RuntimeError(f"{tname} {mode} {model}: not {len(SEEDS)} partitions")
    print("\n  checks: 10 partitions per cell, finite accuracies, no NaN cells")

    _validate_predictions(len(Xr))
    print("  checks: predictions complete (145 unique samples per "
          "target/mode/model/seed)")

    ref_check = _reference_reproduction(accs, dgp)
    print("  reference reproduction: " + ref_check)
    if "max|diff|" in ref_check:
        diff_val = float(ref_check.split("max|diff|")[1].split("pp")[0])
        if diff_val > 0.02:
            raise RuntimeError("P2 reference rows do not reproduce the "
                               "existing positive control: " + ref_check)

    runtime = time.perf_counter() - t_total
    _write_summary(df, targets, oracle, accs, boot_idx, ref_check, runtime,
                   len(Xr))
    print(f"\n  TOTAL runtime: {runtime:.1f} s")
    print(f"  -> {RESULTS_PATH}")
    print(f"  -> {SUMMARY_PATH}")
    print(f"  -> {PRED_PATH}")


def _validate_predictions(n_samples):
    if not PRED_PATH.exists():
        raise RuntimeError("predictions CSV missing")
    pred = pd.read_csv(PRED_PATH)
    problems = []
    for key, g in pred.groupby(["Target", "Mode", "Model", "Seed"]):
        idx = np.sort(g["Sample index (train)"].values)
        if len(idx) != n_samples or not np.array_equal(idx, np.arange(n_samples)):
            problems.append(f"{key}: {len(idx)} rows / "
                            f"{len(np.unique(idx))} unique")
        per_fold = g.groupby("Fold").size()
        if not (per_fold == n_samples // config.N_SPLITS).all():
            problems.append(f"{key}: fold sizes {per_fold.tolist()}")
    if problems:
        raise RuntimeError("prediction completeness check failed:\n"
                           + "\n".join(problems[:20]))


def _reference_reproduction(accs, dgp):
    """P2 rows for the reference targets must equal the old control's rows."""
    if not OLD_RESULTS_PATH.exists():
        return "old results CSV missing; reproduction check skipped"
    old = pd.read_csv(OLD_RESULTS_PATH)
    pairs = [("y_Q (quantum DGP)", "y_Q (reference)"),
             ("y_R (RBF1.30 DGP)", "y_R (reference)")]
    models = [MODEL_Q, MODEL_R, MODEL_T]
    maxdiff = 0.0
    compared = 0
    for old_label, new_name in pairs:
        if (new_name, MODE_P2, MODEL_Q) not in accs:
            continue
        for model in models:
            hit = old[(old["Label"] == old_label) & (old["Model"] == model)]
            if hit.empty or (new_name, MODE_P2, model) not in accs:
                continue
            stored = np.asarray(
                ast.literal_eval(hit.iloc[0]["Per-seed means"]), dtype=float)
            ours = accs[(new_name, MODE_P2, model)]
            maxdiff = max(maxdiff, float(np.max(np.abs(stored - ours))))
            compared += 1
    if compared == 0:
        return "reference targets not in this run; reproduction check skipped"
    return (f"P2 QSVM/matched/tuned rows reproduce positive_control_results.csv "
            f"per-seed means, max|diff| {maxdiff:.3f} pp")


# --------------------------------------------------------------- summary
def _fmt_ms(values):
    return f"{float(np.mean(values)):.2f} +/- {float(np.std(values)):.2f}"


def _pair_defs(targets):
    """(pair label, quantum-arm target, RBF-arm target) in table order."""
    names = {t["name"] for t in targets}
    pairs = []
    if {"y_Q (reference)", "y_R (reference)"} <= names:
        pairs.append(("reference (145-dim alpha)", "y_Q (reference)",
                      "y_R (reference)"))
    for k in EIGEN_KS:
        if f"top{k}_Q" in names and f"top{k}_R" in names:
            pairs.append((f"top-{k} eigen", f"top{k}_Q", f"top{k}_R"))
    for m in CENTER_MS:
        if f"centers{m}_Q" in names and f"centers{m}_R" in names:
            pairs.append((f"centers-{m}", f"centers{m}_Q", f"centers{m}_R"))
    return pairs


def _write_summary(df, targets, oracle, accs, boot_idx, ref_check, runtime,
                   n_samples):
    lines = []
    lines.append("# Positive control v2 - simpler synthetic targets and "
                 "oracle ceiling\n")
    lines.append("Exploratory follow-up to `positive_control.py`. The targets "
                 "are defined after the exploratory phase and are **not "
                 "pre-registered**. All labels are synthetic; only the 145 "
                 "training samples are used; the 63-sample holdout is never "
                 "touched. Preprocessing is StandardScaler -> PCA(6) -> "
                 "MinMax([0, pi]).\n")
    lines.append("`Q` targets use K_Q (the 6-qubit adjacent ZZ kernel); `R` "
                 "targets use K_RBF1.30. Reference rows reuse the existing "
                 "labels (alpha seed 2024). Top-k targets use the top-k "
                 "eigenvectors of the full-145 DGP Gram with coefficients "
                 "a ~ N(0,I_k), seed 7100+k (shared by the Q and R versions). "
                 "Center targets use m KMeans centers (seed 2025) with "
                 "coefficients seed 8000+m. Every label is "
                 "`sign(v - median(v))`. See the module docstring for the "
                 "exact construction.\n")

    lines.append("## Oracle ceiling (first gate)\n")
    lines.append("SVC(kernel='precomputed', C=1e6) trained and scored on the "
                 "same full-145 Gram that generated the labels (no refit, no "
                 "CV). All targets must be >= 95% before any CV number is "
                 "interpreted.\n")
    lines.append("| Target | Arm | n+ / n- | Oracle train acc (%) |")
    lines.append("|---|---|---:|---:|")
    for t in targets:
        lines.append(f"| {t['name']} | {t['arm']} | {t['n_pos']} / "
                     f"{t['n_neg']} | {oracle[t['name']]:.2f} |")
    lines.append(f"\nMinimum oracle accuracy: "
                 f"{min(oracle.values()):.2f}% over {len(oracle)} targets; "
                 f"gate passed.\n")
    for t in targets:
        if t["family"] == "top-k eigen":
            lines.append(f"- {t['name']}: top eigenvalue(s) "
                         f"{np.round(t['meta']['top_eigenvalues'], 3).tolist()}, "
                         f"label-function SD {t['meta']['v_sd']:.4f}, "
                         f"range {t['meta']['v_range']:.4f}.")
        elif t["family"] == "centers":
            lines.append(f"- {t['name']}: centers {t['meta']['centers']}, "
                         f"label-function SD {t['meta']['v_sd']:.4f}, "
                         f"range {t['meta']['v_range']:.4f}.")
    lines.append("")

    lines.append("## Main results\n")
    lines.append("Mean +/- SD over 10 partitions (5 outer folds each, seeds "
                 "42..51); each cell is 10 partition means. Delta = QSVM - "
                 "matched RBF (pp); the 95% CI is a paired percentile "
                 "bootstrap over the 10 partition pairs (10,000 resamples, "
                 f"seed {BOOTSTRAP_SEED}). This is partition/fold noise, not "
                 "a data-sampling interval over the 145 samples.\n")
    lines.append("| Target | Mode | QSVM | matched RBF | RBF tuned | 1-NN | "
                 "Delta Q-RBF (pp) | 95% CI (pp) | Seeds Q>RBF | Oracle (%) |")
    lines.append("|---|---|---|---|---|---|---:|---|---:|---:|")
    for t in targets:
        for mode in (MODE_FIXED, MODE_P2):
            cells = []
            for model in (MODEL_Q, MODEL_R, MODEL_T, MODEL_K):
                cells.append(_fmt_ms(accs[(t["name"], mode, model)]))
            q = accs[(t["name"], mode, MODEL_Q)]
            r = accs[(t["name"], mode, MODEL_R)]
            diffs = q - r
            lo, hi = _bootstrap_ci(diffs, boot_idx)
            lines.append(
                f"| {t['name']} | {mode} | {cells[0]} | {cells[1]} | "
                f"{cells[2]} | {cells[3]} | {np.mean(diffs):+.2f} | "
                f"[{lo:+.2f}, {hi:+.2f}] | {int((diffs > 0).sum())}/10 | "
                f"{oracle[t['name']]:.2f} |")
    lines.append("")

    lines.append("## PASS analysis\n")
    lines.append("Per target pair and mode: the quantum arm passes if "
                 "Delta_Q > 0 and its 95% CI low is > 0; the RBF null passes "
                 "if Delta_R <= 0 (matched RBF >= QSVM). The stricter null "
                 "criterion (CI high < 0) is also shown.\n")
    lines.append("| Pair | Mode | Delta quantum arm (CI) | Delta null arm "
                 "(CI) | Q arm CI > 0 | Null RBF>=Q | Null CI < 0 | PASS |")
    lines.append("|---|---|---:|---:|:---:|:---:|:---:|:---:|")
    pair_rows = []
    for pair, tq, tr in _pair_defs(targets):
        for mode in (MODE_FIXED, MODE_P2):
            dq = accs[(tq, mode, MODEL_Q)] - accs[(tq, mode, MODEL_R)]
            dr = accs[(tr, mode, MODEL_Q)] - accs[(tr, mode, MODEL_R)]
            lq, hq = _bootstrap_ci(dq, boot_idx)
            lr, hr = _bootstrap_ci(dr, boot_idx)
            q_pass = bool(np.mean(dq) > 0 and lq > 0)
            null_pass = bool(np.mean(dr) <= 0)
            null_ci = bool(hr < 0)
            passed = q_pass and null_pass
            pair_rows.append((pair, mode, passed, q_pass, null_pass, null_ci))
            lines.append(
                f"| {pair} | {mode} | {np.mean(dq):+.2f} "
                f"[{lq:+.2f}, {hq:+.2f}] | {np.mean(dr):+.2f} "
                f"[{lr:+.2f}, {hr:+.2f}] | {'yes' if q_pass else 'no'} | "
                f"{'yes' if null_pass else 'no'} | "
                f"{'yes' if null_ci else 'no'} | "
                f"{'PASS' if passed else 'no'} |")
    lines.append("")
    passing = [r for r in pair_rows if r[2]]
    strict = [r for r in pair_rows if r[2] and r[5]]
    if passing:
        lines.append("**PASS:** " + "; ".join(f"{p} / {m}" for p, m, *_ in
                                             passing) + ".\n")
    else:
        lines.append("**No target pair passes** the stated rule in either "
                     "mode (Q arm CI excludes 0 and null RBF >= Q).\n")
    if strict:
        lines.append("With the stricter null criterion (null CI entirely "
                     "below 0) the passing cells are: "
                     + "; ".join(f"{p} / {m}" for p, m, *_ in strict) + ".\n")
    else:
        lines.append("No passing cell also has the null CI entirely below 0.\n")

    lines.append("## Verification\n")
    lines.append(f"- Targets: {len(targets)}; all have 145 labels, both "
                 f"classes >= 40 (observed 72/73 for every target), oracle "
                 f">= {ORACLE_MIN_PCT:.0f}% (min "
                 f"{min(oracle.values()):.2f}%).")
    lines.append(f"- Table: {len(df)} rows = {len(targets)} targets x 2 modes "
                 f"x 4 models; exactly 10 partition means per cell; no NaN "
                 f"cells; all accuracies finite.")
    lines.append(f"- Predictions: every (Target, Mode, Model, Seed) cell has "
                 f"{n_samples} unique samples (indices 0..{n_samples-1}) and "
                 f"29 samples per outer fold.")
    lines.append(f"- {ref_check}.")
    lines.append(f"- Holdout 63 samples: not loaded into any fit, selection "
                 f"or score.")
    lines.append(f"- Runtime: {runtime:.1f} s on this machine.")
    lines.append("")
    lines.append("## Notes\n")
    lines.append("- `not applicable` in the CSV marks cells where delta "
                 "Q-matched is not applicable; `Delta vs matched` is filled "
                 "on the QSVM row and is 0 on the matched-RBF row.")
    lines.append("- The reference rows are the same labels as the original "
                 "positive control; their P2 numbers are cross-checked "
                 "against `positive_control_results.csv`.")
    lines.append("- Fixed prep is the P1 diagnostic (no refit); P2 refit is "
                 "the clean protocol. The holdout is never used.")
    SUMMARY_PATH.write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()
