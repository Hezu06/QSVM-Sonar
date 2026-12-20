"""PCA dimension sweep: quantum kernel and classical baselines at d = 6 / 10 / 15 / 60.

Question
--------
The headline experiments compress the 60 Sonar features to 6 PCA components
because the quantum feature map has 6 qubits.  Classical kernels on the full
60-D input reach up to 84.48% (Laplacian) versus 74.97-76.69% in 6-PC.  This
module measures how much of that gap is caused by the compression: it reruns
the clean nested protocol of ``clean_protocol.py`` at intermediate PCA
dimensions and at 60-D without PCA.

Protocol (identical to ``clean_protocol.py``)
---------------------------------------------
* ``X, y = data.load_raw(); split = data.make_split(X, y)``: the 145 training
  samples only; the 63 holdout samples are never used.
* Outer ``StratifiedKFold(5, shuffle=True, random_state=seed)`` for seeds
  42..51; inner ``StratifiedKFold(5, shuffle=True, random_state=7)``.
* d in {6, 10, 15}: ``Preprocessor(n_components=d)`` (StandardScaler ->
  PCA(d) -> MinMax[0, pi]) is refit on the inner-train of every inner split and
  on the outer-train for the outer score.
* d = 60 means NO PCA: StandardScaler -> MinMax[0, pi] on all 60 standardised
  features, the preprocessing of the 60-D rows of ``p2_60d_btqk.py``
  (classical models only).
* Ties in the inner validation go to the first maximum in grid order.

Models
------
Quantum (C only)    d qubits: RY(x_i) on wire i, then (d-1) adjacent
                    CNOT(i,i+1) - RZ(x_i x_{i+1}) - CNOT(i,i+1) blocks (the
                    construction of ``quantum_kernel.feature_map`` with d
                    wires); fidelity kernel; C in ``config.QUANTUM_C_GRID``.
                    States come from a closed form for arbitrary d
                    (``statevector``), a generalisation of
                    ``clean_protocol._statevector_exact``.  d = 6 is NOT
                    rerun: the ``Quantum (C only)`` rows of
                    ``results/clean_protocol_predictions.csv`` are reused
                    (``Source = reused clean_protocol``).
RBF tuned (C,gamma) ``models.rbf_grid()`` for d = 6, 10, 15;
                    ``config.RBF_C_GRID x config.RBF_GAMMA_GRID_60D`` for d = 60.
Linear (C)          ``models.linear_grid()`` for every d.
Laplacian (gamma,C) the grid of the ``Laplacian (6-PC, gamma,C)`` row of
                    ``results/p2_6pc_ablation.csv`` (``pc6_classical``) for
                    d = 6, 10, 15, and of the ``Laplacian 60-D no PCA
                    (gamma,C)`` row of ``p2_60d_btqk.py``
                    (``full_dim.KERNELS['laplacian']``) for d = 60.

Inference: corrected resampled t-test on the fold differences (Nadeau &
Bengio), mirroring ``clean_protocol.run_h6``: SE = sqrt((1/(k*r) +
n_test/n_train) * var(fold diffs)), df = k*r - 1, two-sided raw p, 95% CI =
mean +/- t_{0.975, df} * SE.

Run:    python -m sonar_qsvm.pca_dim_sweep            validation + full sweep
        python -m sonar_qsvm.pca_dim_sweep --smoke    seed 42 only, writes nothing

Outputs (all new files)
-----------------------
results/pca_dim_sweep_predictions.csv  one row per prediction
results/pca_dim_sweep_results.csv      one row per (model, d)
results/pca_dim_sweep_picks.csv        selected configuration per (model, d, seed, fold)
results/pca_dim_sweep_variance.csv     PCA explained variance for d = 6, 10, 15
results/pca_dim_sweep_inference.csv   corrected resampled t-tests
"""

import argparse
import ast
import time

import numpy as np
import pandas as pd
import pennylane as qml
from scipy import stats
from sklearn.metrics import accuracy_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from sklearn.svm import SVC

from . import config, data, pc6_classical
from .clean_protocol import SEEDS
from .clean_protocol import _statevector_exact as _reference_statevector_6
from .full_dim import KERNELS, laplacian_kernel
from .models import linear_grid, rbf_grid
from .preprocessing import Preprocessor
from .quantum_kernel import feature_map, gram
from .quantum_kernel import states as pennylane_states

PCA_DIMS = [6, 10, 15]
FULL_DIM = 60
ALL_DIMS = PCA_DIMS + [FULL_DIM]
VALIDATION_SEED = 20261219
REPRO_TOL = 0.01

QUANTUM = "Quantum (C only)"
RBF = "RBF tuned (C,gamma)"
LINEAR = "Linear (C)"
LAPLACIAN = "Laplacian (gamma,C)"
MODEL_ORDER = [QUANTUM, RBF, LINEAR, LAPLACIAN]

LAPLACIAN_6PC_REF = "Laplacian (6-PC, gamma,C)"        # p2_6pc_ablation.csv
LAPLACIAN_60D_REF = "Laplacian 60-D no PCA (gamma,C)"  # p2_60d_btqk.csv

SOURCE_COMPUTED = "computed pca_dim_sweep"
SOURCE_REUSED = "reused clean_protocol"

RESULTS_PATH = config.RESULTS_DIR / "pca_dim_sweep_results.csv"
PREDICTIONS_PATH = config.RESULTS_DIR / "pca_dim_sweep_predictions.csv"
PICKS_PATH = config.RESULTS_DIR / "pca_dim_sweep_picks.csv"
INFERENCE_PATH = config.RESULTS_DIR / "pca_dim_sweep_inference.csv"
VARIANCE_PATH = config.RESULTS_DIR / "pca_dim_variance.csv"
CLEAN_RESULTS = config.RESULTS_DIR / "clean_protocol_results.csv"
CLEAN_PREDICTIONS = config.RESULTS_DIR / "clean_protocol_predictions.csv"
CLEAN_PICKS = config.RESULTS_DIR / "clean_protocol_picks.csv"
ABLATION_6PC_RESULTS = config.RESULTS_DIR / "p2_6pc_ablation.csv"
P2_60D_RESULTS = config.RESULTS_DIR / "p2_60d_btqk.csv"

PRED_COLS = ["d", "Model", "Seed", "Fold", "Sample index", "y_true", "y_pred",
             "Source"]
PICK_COLS = ["d", "Model", "Seed", "Fold", "Selected", "Selected C",
             "Selected gamma", "Inner val mean (%)", "Outer fold acc (%)",
             "Source"]
RESULT_COLS = ["Model", "d", "Input", "Mean across seeds (%)",
               "SD across seeds (%)", "Min (%)", "Max (%)", "Per-seed means",
               "N seeds", "Runtime (s)", "Source", "Reused runtime (s)",
               "Reference file", "Reference row", "Reference mean (%)",
               "Reference SD (%)", "|Mean diff| (pp)", "|SD diff| (pp)",
               "Reproduction check", "Statevector checks",
               "Statevector max|diff|", "Statevector check"]

# Execution order.  The three d = 6 classical jobs come first so that the
# reproduction check runs before anything expensive.
JOBS = [
    (LINEAR, 6), (RBF, 6), (LAPLACIAN, 6),
    (LAPLACIAN, FULL_DIM),
    (QUANTUM, 6),
    (QUANTUM, 10), (QUANTUM, 15),
    (RBF, 10), (RBF, 15), (RBF, FULL_DIM),
    (LINEAR, 10), (LINEAR, 15), (LINEAR, FULL_DIM),
    (LAPLACIAN, 10), (LAPLACIAN, 15),
]


def input_label(d):
    return "60-D no PCA" if d == FULL_DIM else f"PCA-{d}"


# ---------------------------------------------------------------- statevector
def _bits(d):
    """(2**d, d) basis-bit table; wire 0 is the most significant bit."""
    return (np.arange(1 << d)[:, None] >> np.arange(d - 1, -1, -1)) & 1


def statevector(X):
    """Closed-form statevector of the d-qubit map for a batch of rows (n, d).

    RY(x_i)|0> = cos(x_i/2)|0> + sin(x_i/2)|1> gives amplitudes that factor
    over wires, and each CNOT(i,i+1)-RZ(x_i x_{i+1})-CNOT(i,i+1) block equals
    exp(-i/2 * x_i x_{i+1} Z_i Z_{i+1}), so the phase of a basis state is
    -1/2 * sum_i x_i x_{i+1} z_i z_{i+1} with z = +/-1 the Z eigenvalues.
    Generalises ``clean_protocol._statevector_exact`` to any d.
    """
    X = np.asarray(X, dtype=float)
    n, d = X.shape
    dim = 1 << d
    bits = _bits(d)
    sgn = (2 * bits - 1).astype(float)
    amp = np.ones((n, dim))
    for i in range(d):
        amp *= np.where(bits[:, i][None, :] == 1,
                        np.sin(X[:, i] / 2)[:, None],
                        np.cos(X[:, i] / 2)[:, None])
    phase = np.zeros((n, dim))
    for i in range(d - 1):
        phase += (-0.5 * (X[:, i] * X[:, i + 1])[:, None]
                  * sgn[:, i][None, :] * sgn[:, i + 1][None, :])
    return amp * np.exp(1j * phase)


def pennylane_circuit(d):
    """Reference QNode: same gate sequence on ``default.qubit`` with d wires."""
    dev = qml.device("default.qubit", wires=d)

    @qml.qnode(dev)
    def circuit(x):
        for i in range(d):
            qml.RY(x[i], wires=i)
        for i in range(d - 1):
            qml.CNOT(wires=[i, i + 1])
            qml.RZ(x[i] * x[i + 1], wires=i + 1)
            qml.CNOT(wires=[i, i + 1])
        return qml.state()

    return circuit


def validate_state_backend(seed=VALIDATION_SEED):
    """Validation checks 1-2; raises RuntimeError on any failure."""
    rng = np.random.default_rng(seed)
    rows = []

    def add(check, d, n, reference, ours, theirs, tol):
        ours, theirs = np.asarray(ours), np.asarray(theirs)
        if ours.shape != theirs.shape:
            raise RuntimeError(f"{check}: shape {ours.shape} vs {theirs.shape}")
        diff = float(np.abs(ours - theirs).max())
        norm_err = float(np.abs((np.abs(ours) ** 2).sum(axis=1) - 1.0).max())
        ok = bool(diff < tol)
        rows.append({"Check": check, "d": int(d), "n inputs": int(n),
                     "Reference": reference, "max|diff|": diff,
                     "Tolerance": tol, "PASS": ok})
        print(f"  [{'PASS' if ok else 'FAIL'}] {check:50s} max|diff| = "
              f"{diff:.3e}  (tol {tol:g}, {n} inputs, {theirs.shape[1]} "
              f"amplitudes, max |norm-1| = {norm_err:.1e})")
        return diff

    X = rng.uniform(0, np.pi, size=(20, 6))
    add("1a d=6 vs clean_protocol._statevector_exact", 6, 20,
        "clean_protocol._statevector_exact", statevector(X),
        _reference_statevector_6(X), 1e-12)
    X = rng.uniform(0, np.pi, size=(5, 6))
    add("1b d=6 vs PennyLane quantum_kernel.feature_map", 6, 5,
        "PennyLane quantum_kernel.feature_map", statevector(X),
        pennylane_states(X, feature_map), 1e-9)
    for d in (10, 15):
        X = rng.uniform(0, np.pi, size=(3, d))
        circuit = pennylane_circuit(d)
        ref = np.array([circuit(x) for x in X])
        add(f"2 d={d} vs PennyLane QNode (default.qubit)", d, 3,
            "PennyLane default.qubit, same gate sequence", statevector(X),
            ref, 1e-9)
    table = pd.DataFrame(rows)
    if not table["PASS"].all():
        raise RuntimeError("Statevector validation failed:\n"
                           + table.to_string(index=False))
    print(f"  statevector checks passed (max |diff| over all checks = "
          f"{table['max|diff|'].max():.3e})")
    return table


# ------------------------------------------------------------- preprocessing
class Prep60:
    """StandardScaler -> MinMax([0, pi]) on all 60 features; no PCA, no L1.

    Same two steps as ``p2_60d_btqk.Prep60``, the preprocessing of the 60-D
    rows of that module.
    """

    def fit(self, X):
        self.scaler = StandardScaler().fit(X)
        self.angle = MinMaxScaler((0, np.pi)).fit(self.scaler.transform(X))
        return self

    def transform(self, X):
        return self.angle.transform(self.scaler.transform(X))


def make_preprocessor(d):
    return Prep60() if d == FULL_DIM else Preprocessor(n_components=d)


# -------------------------------------------------------------------- grids
def _quantum_grid(d):
    return [{"C": float(c)} for c in config.QUANTUM_C_GRID]


def _rbf_grid(d):
    if d == FULL_DIM:
        return [{"C": c, "gamma": g}
                for c in config.RBF_C_GRID for g in config.RBF_GAMMA_GRID_60D]
    return rbf_grid()


def _linear_grid(d):
    return linear_grid()


def _laplacian_gammas_cs(d):
    if d == FULL_DIM:
        return list(KERNELS["laplacian"][1]), list(KERNELS["laplacian"][2])
    return (list(pc6_classical.GAMMAS["laplacian"]),
            list(pc6_classical.C_GRID))


def _laplacian_grid(d):
    gammas, cs = _laplacian_gammas_cs(d)
    return [{"gamma": float(g), "C": float(c)} for g in gammas for c in cs]


def model_specs():
    """name -> kind, kernel, dims, grid builder."""
    return {
        QUANTUM: {"kind": "quantum", "kernel": None, "dims": list(PCA_DIMS),
                  "grid": _quantum_grid},
        RBF: {"kind": "sklearn", "kernel": "rbf", "dims": list(ALL_DIMS),
              "grid": _rbf_grid},
        LINEAR: {"kind": "sklearn", "kernel": "linear", "dims": list(ALL_DIMS),
                 "grid": _linear_grid},
        LAPLACIAN: {"kind": "laplacian", "kernel": None,
                    "dims": list(ALL_DIMS), "grid": _laplacian_grid},
    }


def _grid_provenance():
    """The two Laplacian grids must be the ones documented by their CSV rows."""
    checks = []

    def note_of(path, model):
        df = pd.read_csv(path)
        hit = df[df["Model"] == model]
        if len(hit) != 1:
            raise FileNotFoundError(f"no unique row '{model}' in {path}")
        col = "Note" if "Note" in hit.columns else "note"
        return str(hit.iloc[0][col])

    for d, path, model in ((6, ABLATION_6PC_RESULTS, LAPLACIAN_6PC_REF),
                           (FULL_DIM, P2_60D_RESULTS, LAPLACIAN_60D_REF)):
        gammas, cs = _laplacian_gammas_cs(d)
        note = note_of(path, model)
        ok = str(gammas) in note and str(cs) in note
        checks.append({"d": d, "File": path.name, "Row": model,
                       "gamma grid": str(gammas), "C grid": str(cs),
                       "Grid documented in CSV note": bool(ok)})
        print(f"  [{'PASS' if ok else 'FAIL'}] Laplacian grid d={d}: gamma "
              f"{gammas}, C {cs} == grid documented in {path.name} row "
              f"'{model}'")
    if not all(c["Grid documented in CSV note"] for c in checks):
        raise RuntimeError("Laplacian grid provenance check failed:\n"
                           + pd.DataFrame(checks).to_string(index=False))
    return checks


# ---------------------------------------------------------------- nested CV
def _inner_folds(y):
    """5 inner fold stratified, seed 7 - as clean_protocol._inner_folds."""
    inner = StratifiedKFold(config.INNER_SPLITS, shuffle=True,
                            random_state=config.INNER_SEED)
    return list(inner.split(np.zeros(len(y)), y))


def _param_key(kind, params):
    return float(params["gamma"]) if kind == "laplacian" else None


def _fit_context(kind, d, X_fit_raw):
    """Preprocessing (and quantum states / Gram) fitted on one fit set."""
    prep = make_preprocessor(d).fit(X_fit_raw)
    A = prep.transform(X_fit_raw)
    if kind == "quantum":
        S = statevector(A)
        return {"prep": prep, "A": A, "S": S, "K": gram(S)}
    return {"prep": prep, "A": A}


def _matrices(kind, ctx, X_val_raw, key):
    """(fit matrix, validation matrix) for one grid key.

    Validation rows always go through the preprocessing fitted on the fit set.
    """
    if kind == "quantum":
        S_val = statevector(ctx["prep"].transform(X_val_raw))
        return ctx["K"], gram(ctx["S"], S_val)
    if kind == "laplacian":
        B = ctx["prep"].transform(X_val_raw)
        return (laplacian_kernel(ctx["A"], ctx["A"], key),
                laplacian_kernel(B, ctx["A"], key))
    return ctx["A"], ctx["prep"].transform(X_val_raw)


def _predict(kind, kernel, fit_mat, val_mat, params, y_fit):
    if kind == "sklearn":
        clf = SVC(kernel=kernel, **params)
    else:
        clf = SVC(kernel="precomputed", C=params["C"])
    return clf.fit(fit_mat, y_fit).predict(val_mat)


def _select(kind, kernel, grid, d, X_tr_raw, y_tr):
    """Select on inner validation; preprocessing refit on every inner split.

    Ties go to the first maximum in grid order (np.argmax), as in
    ``clean_protocol._select_sklearn`` / ``_select_quantum``.  Each config
    accumulates its fold accuracies in fold order, so the sums are the same
    as in those functions.
    """
    folds = _inner_folds(y_tr)
    keys = sorted({_param_key(kind, p) for p in grid})
    scores = np.zeros(len(grid))
    for itr, iva in folds:
        ctx = _fit_context(kind, d, X_tr_raw[itr])
        mats = {key: _matrices(kind, ctx, X_tr_raw[iva], key) for key in keys}
        for j, params in enumerate(grid):
            fit_mat, val_mat = mats[_param_key(kind, params)]
            pred = _predict(kind, kernel, fit_mat, val_mat, params, y_tr[itr])
            scores[j] += accuracy_score(y_tr[iva], pred)
    best = int(np.argmax(scores))
    return dict(grid[best]), float(scores[best] / len(folds))


def _score_outer(kind, kernel, d, X_raw, y, tr, va, params):
    """Refit preprocessing on the outer-train, train the pick, score the fold."""
    ctx = _fit_context(kind, d, X_raw[tr])
    fit_mat, val_mat = _matrices(kind, ctx, X_raw[va],
                                 _param_key(kind, params))
    pred = _predict(kind, kernel, fit_mat, val_mat, params, y[tr])
    return float(accuracy_score(y[va], pred) * 100), pred


def _fmt_params(kind, params):
    if kind == "laplacian":
        return f"gamma={params['gamma']:g}, C={params['C']:g}"
    if "gamma" in params:
        g = params["gamma"]
        g = g if isinstance(g, str) else f"{g:g}"
        return f"C={params['C']:g}, gamma={g}"
    return f"C={params['C']:g}"


def run_partition(name, spec, d, X_raw, y, seed):
    """One (model, d) on one outer partition: pick rows and prediction rows."""
    kind, kernel = spec["kind"], spec["kernel"]
    grid = spec["grid"](d)
    outer = StratifiedKFold(config.N_SPLITS, shuffle=True, random_state=seed)
    pick_rows, pred_rows = [], []
    for fold, (tr, va) in enumerate(outer.split(X_raw, y)):
        best, inner_best = _select(kind, kernel, grid, d, X_raw[tr], y[tr])
        acc, pred = _score_outer(kind, kernel, d, X_raw, y, tr, va, best)
        pick_rows.append({
            "d": int(d), "Model": name, "Seed": int(seed), "Fold": int(fold),
            "Selected": _fmt_params(kind, best),
            "Selected C": float(best["C"]),
            "Selected gamma": best["gamma"] if "gamma" in best else np.nan,
            "Inner val mean (%)": round(inner_best * 100, 4),
            "Outer fold acc (%)": round(acc, 4),
            "Source": SOURCE_COMPUTED,
        })
        for i, idx in enumerate(va):
            pred_rows.append({
                "d": int(d), "Model": name, "Seed": int(seed),
                "Fold": int(fold), "Sample index": int(idx),
                "y_true": int(y[idx]), "y_pred": int(pred[i]),
                "Source": SOURCE_COMPUTED,
            })
    return pick_rows, pred_rows


# ---------------------------------------------------- fold-level bookkeeping
def _fold_sets(df):
    """(model, d, seed, fold) -> sorted tuple of validation sample indices."""
    return df.groupby(["Model", "d", "Seed", "Fold"], sort=True)[
        "Sample index"].agg(lambda s: tuple(sorted(int(i) for i in s)))


def _fold_table(df):
    """(model, d, seed, fold) -> accuracy (%); all models must share folds."""
    correct = (df["y_true"].values == df["y_pred"].values).astype(float)
    acc = (df.assign(_correct=correct)
           .groupby(["Model", "d", "Seed", "Fold"], sort=True)["_correct"]
           .mean() * 100)
    acc = {(m, int(d), int(s), int(f)): float(v)
           for (m, d, s, f), v in acc.items()}
    n_distinct = _fold_sets(df).groupby(level=["Seed", "Fold"]).nunique()
    if not (n_distinct == 1).all():
        raise RuntimeError("Validation sets differ between models at "
                           f"{list(n_distinct[n_distinct != 1].index)}")
    return acc


def _per_seed_means(acc, name, d, seeds):
    return [float(np.mean([acc[(name, int(d), int(s), f)]
                           for f in range(config.N_SPLITS)])) for s in seeds]


def _validate_predictions(df, seeds):
    """Each sample exactly once per (model, d, seed); equal fold sizes."""
    n = len(data.make_split(*data.load_raw()).y_train)
    problems = []
    for (model, d, seed), g in df.groupby(["Model", "d", "Seed"], sort=False):
        idx = np.sort(g["Sample index"].values)
        if len(idx) != n or not np.array_equal(idx, np.arange(n)):
            problems.append(f"{model} d={d} seed={seed}: {len(idx)} rows, "
                            f"{len(np.unique(idx))} unique")
        per_fold = g.groupby("Fold").size()
        if not (per_fold == n // config.N_SPLITS).all():
            problems.append(f"{model} d={d} seed={seed}: fold sizes "
                            f"{per_fold.tolist()}")
    if problems:
        raise RuntimeError("Prediction completeness check failed:\n"
                           + "\n".join(problems))
    print(f"  OK predictions: each sample exactly once per (model, d, seed): "
          f"{df['Model'].nunique()} models x {df['d'].nunique()} levels of d x "
          f"{len(seeds)} seeds x {n} samples = {len(df)} rows.")


def _check_picks_consistency(pick_df, acc):
    """Stored fold accuracies equal the accuracies recomputed from predictions."""
    worst = {SOURCE_COMPUTED: 0.0, SOURCE_REUSED: 0.0}
    for r in pick_df.to_dict("records"):
        ref = acc[(r["Model"], int(r["d"]), int(r["Seed"]), int(r["Fold"]))]
        worst[r["Source"]] = max(worst[r["Source"]],
                                 abs(float(r["Outer fold acc (%)"]) - ref))
    # This module stores the accuracy rounded to 4 decimals; the reused
    # clean_protocol_picks.csv stores it rounded to 2 decimals.  Tolerances are
    # half a rounding unit in each case.
    if worst[SOURCE_COMPUTED] > 5e-5 + 1e-9 or worst[SOURCE_REUSED] > 0.005 + 1e-9:
        raise RuntimeError(f"pick rows disagree with predictions: {worst}")
    return worst


# ------------------------------------------------------------- reuse of d = 6
def _reuse_quantum_d6(seeds):
    """d = 6 Quantum is not rerun: read the clean-protocol artifacts."""
    pred = pd.read_csv(CLEAN_PREDICTIONS)
    pred = pred[(pred["Model"] == QUANTUM) & pred["Seed"].isin(seeds)].copy()
    if pred.empty:
        raise FileNotFoundError(f"no '{QUANTUM}' rows in {CLEAN_PREDICTIONS}")
    pred["d"] = 6
    pred["Source"] = SOURCE_REUSED
    pred = pred[PRED_COLS].to_dict("records")

    picks = pd.read_csv(CLEAN_PICKS)
    picks = picks[(picks["Model"] == QUANTUM) & picks["Seed"].isin(seeds)]
    k_rows = []
    for r in picks.to_dict("records"):
        params = ast.literal_eval(r["Selected"])
        k_rows.append({
            "d": 6, "Model": QUANTUM, "Seed": int(r["Seed"]),
            "Fold": int(r["Fold"]),
            "Selected": f"C={float(params['C']):g}",
            "Selected C": float(params["C"]), "Selected gamma": np.nan,
            "Inner val mean (%)": float(r["Inner val mean (%)"]),
            "Outer fold acc (%)": float(r["Outer fold acc (%)"]),
            "Source": SOURCE_REUSED,
        })
    res = pd.read_csv(CLEAN_RESULTS)
    hit = res[res["Model"] == QUANTUM]
    if len(hit) != 1:
        raise FileNotFoundError(f"no unique '{QUANTUM}' row in {CLEAN_RESULTS}")
    ref = {"file": CLEAN_RESULTS.name, "row": QUANTUM, "reuse": True,
           "mean": float(hit.iloc[0]["Mean across seeds (%)"]),
           "sd": float(hit.iloc[0]["SD across seeds (%)"]),
           "runtime": float(hit.iloc[0]["Runtime (s)"])}
    print(f"  {QUANTUM} d=6 : NOT rerun; {len(pred)} prediction rows and "
          f"{len(k_rows)} pick rows reused from {CLEAN_PREDICTIONS.name} / "
          f"{CLEAN_PICKS.name} (Source = '{SOURCE_REUSED}')", flush=True)
    return pred, k_rows, ref


# -------------------------------------------------------------- reproduction
def _reference_row(path, model, mean_col, sd_col, reuse=False):
    df = pd.read_csv(path)
    hit = df[df["Model"] == model]
    if len(hit) != 1:
        return None
    return {"file": path.name, "row": model, "reuse": reuse,
            "mean": float(hit.iloc[0][mean_col]),
            "sd": float(hit.iloc[0][sd_col])}


def _laplacian_6pc_reference():
    """Reference for the Laplacian 6-PC row.

    The task brief cites ``results/p2_60d_btqk.csv`` (column ``P2 mean (%)``)
    for this value; that file holds no 6-PC row, so the row is looked up in
    the file that actually holds it.  Which file was used is reported.
    """
    ref = _reference_row(P2_60D_RESULTS, LAPLACIAN_6PC_REF,
                         "P2 mean (%)", "P2 SD (%)")
    if ref is not None:
        return ref
    ref = _reference_row(ABLATION_6PC_RESULTS, LAPLACIAN_6PC_REF,
                         "P2 mean", "P2 SD")
    if ref is None:
        raise FileNotFoundError(f"no row '{LAPLACIAN_6PC_REF}' in "
                                f"{ABLATION_6PC_RESULTS}")
    print(f"  NOTE: the brief cites {P2_60D_RESULTS.name} (column 'P2 mean (%)')"
          f" for the Laplacian 6-PC reference, but that file has no "
          f"'{LAPLACIAN_6PC_REF}' row; the reference is read from "
          f"{ref['file']} (columns 'P2 mean', 'P2 SD'), which holds it.")
    return ref


def _find_reference(name, d):
    if (name, d) in {(LINEAR, 6), (RBF, 6), (QUANTUM, 6)}:
        return _reference_row(CLEAN_RESULTS, name, "Mean across seeds (%)",
                              "SD across seeds (%)", reuse=(name == QUANTUM))
    if (name, d) == (LAPLACIAN, 6):
        return _laplacian_6pc_reference()
    if (name, d) == (LAPLACIAN, FULL_DIM):
        return _reference_row(P2_60D_RESULTS, LAPLACIAN_60D_REF,
                              "P2 mean (%)", "P2 SD (%)")
    return None


def _attach_reproduction(row, name, d, mean, sd, smoke):
    """Validation check 3 (plus the 60-D Laplacian check); raises on failure."""
    ref = _find_reference(name, d)
    if ref is None:
        return
    dm = abs(mean - ref["mean"])
    ds = abs(sd - ref["sd"])
    row.update({
        "Reference file": ref["file"], "Reference row": ref["row"],
        "Reference mean (%)": ref["mean"], "Reference SD (%)": ref["sd"],
        "|Mean diff| (pp)": round(dm, 4), "|SD diff| (pp)": round(ds, 4),
    })
    label = "reused rows vs stored summary" if ref["reuse"] else "reproduction"
    if smoke:
        row["Reproduction check"] = "skipped (smoke: 1 seed)"
        return
    ok = dm <= REPRO_TOL and ds <= REPRO_TOL
    row["Reproduction check"] = f"{label}: PASS" if ok else f"{label}: FAIL"
    print(f"  [{'PASS' if ok else 'FAIL'}] {label} {name} d={d}: this run "
          f"{mean:.4f} +/- {sd:.4f} vs {ref['file']} '{ref['row']}' "
          f"{ref['mean']:.2f} +/- {ref['sd']:.2f}; |diff| mean {dm:.4f}, "
          f"SD {ds:.4f} (tolerance {REPRO_TOL})", flush=True)
    if not ok:
        raise RuntimeError(f"Reproduction check FAILED for {name} d={d}: "
                           f"mean |diff| {dm:.4f}, SD |diff| {ds:.4f} "
                           f"(tolerance {REPRO_TOL}). Stopping.")


def _attach_state_checks(row, d, state_checks):
    sub = state_checks[state_checks["d"] == d]
    if sub.empty:
        return
    row["Statevector checks"] = "; ".join(
        f"{r['Check']}: max|diff|={r['max|diff|']:.3e} ({r['n inputs']} "
        f"inputs, tol {r['Tolerance']:g})" for r in sub.to_dict("records"))
    row["Statevector max|diff|"] = float(sub["max|diff|"].max())
    row["Statevector check"] = "PASS"


# ------------------------------------------------------------------ variance
def variance_table(Xr):
    """PCA explained variance of the 145 training samples (descriptive only)."""
    rows = []
    for d in PCA_DIMS:
        prep = Preprocessor(n_components=d).fit(Xr)
        ratios = prep.pca.explained_variance_ratio_ * 100
        row = {"d": int(d), "Input": input_label(d),
               "N samples": int(len(Xr)), "N features": int(Xr.shape[1]),
               "Sum explained variance (%)": round(float(ratios.sum()), 4)}
        for k in range(max(PCA_DIMS)):
            row[f"PC{k + 1} ratio (%)"] = (round(float(ratios[k]), 4)
                                           if k < d else np.nan)
        row["Note"] = ("Descriptive only: PCA fitted once on the 145 training "
                       "samples (StandardScaler -> PCA(d)); the CV protocol "
                       "refits PCA on every inner-train / outer-train.")
        rows.append(row)
    return pd.DataFrame(rows)


# ----------------------------------------------------------------- inference
def comparisons():
    comps = []
    for d in PCA_DIMS:
        comps.append(("within d", f"Quantum - RBF tuned (d={d})",
                      (QUANTUM, d), (RBF, d)))
        comps.append(("within d", f"Quantum - Linear (d={d})",
                      (QUANTUM, d), (LINEAR, d)))
    for name in MODEL_ORDER:
        for d in (10, 15):
            comps.append(("across d", f"{name}: d={d} vs d=6",
                          (name, d), (name, 6)))
    for name in (RBF, LINEAR, LAPLACIAN):
        comps.append(("across d", f"{name}: d={FULL_DIM} vs d=6",
                      (name, FULL_DIM), (name, 6)))
    for name in (LAPLACIAN, RBF, LINEAR):
        comps.append(("pipeline", f"Quantum d=6 - {name} d={FULL_DIM}",
                      (QUANTUM, 6), (name, FULL_DIM)))
    return comps


def inference_table(df, seeds):
    """Corrected resampled t-test on the fold differences (clean_protocol.run_h6)."""
    acc = _fold_table(df)
    have = {(m, d) for (m, d, _, _) in acc}
    k = config.N_SPLITS
    r = len(seeds)
    n_folds_total = k * r
    sets = _fold_sets(df)
    m0, d0 = df["Model"].iloc[0], int(df["d"].iloc[0])
    n_test = len(sets[(m0, d0, int(seeds[0]), 0)])
    n_all = int(df["Sample index"].max()) + 1
    n_train = n_all - n_test
    if n_test * k != n_all:
        raise RuntimeError(f"fold sizes inconsistent: n_test={n_test}, "
                           f"n_all={n_all}")
    factor = 1.0 / n_folds_total + n_test / n_train
    df_t = n_folds_total - 1
    t_crit = float(stats.t.ppf(0.975, df_t))
    note = ("Corrected resampled t-test (Nadeau & Bengio 2003) on the fold "
            "accuracy differences, paired by (seed, fold): SE = sqrt((1/(k*r) "
            "+ n_test/n_train) * var(fold diffs)), df = k*r - 1; two-sided raw "
            "p, no multiplicity correction (exploratory); 95% CI = mean +/- "
            "t_{0.975, df} * SE. Fold differences share samples across "
            "partitions; the correction does not fully model that dependence.")
    source = {(r["Model"], int(r["d"])): r["Source"]
              for r in df[PRED_COLS].to_dict("records")}
    rows = []
    for family, label, a, b in comparisons():
        if a not in have or b not in have:
            continue
        diffs = np.array([acc[(a[0], a[1], int(s), f)] - acc[(b[0], b[1], int(s), f)]
                          for s in seeds for f in range(k)])
        mean_d = float(diffs.mean())
        sd_d = float(diffs.std(ddof=1))
        se_corr = float(np.sqrt(factor * np.var(diffs, ddof=1)))
        if se_corr > 1e-12:
            t = mean_d / se_corr
        else:
            t = 0.0 if abs(mean_d) < 1e-12 else np.inf
        p = float(2 * stats.t.sf(abs(t), df_t)) if np.isfinite(t) else 0.0
        rows.append({
            "Family": family, "Comparison": label,
            "Model A": a[0], "d A": int(a[1]), "Model B": b[0], "d B": int(b[1]),
            "Mean diff (pp)": round(mean_d, 4),
            "SD fold diffs (pp)": round(sd_d, 4),
            "Corrected SE (pp)": round(se_corr, 4),
            "t": round(float(t), 4) if np.isfinite(t) else "inf",
            "df": df_t, "p raw": p,
            "CI low (pp)": round(mean_d - t_crit * se_corr, 4),
            "CI high (pp)": round(mean_d + t_crit * se_corr, 4),
            "t crit": round(t_crit, 5),
            "N fold diffs": n_folds_total, "k folds": k, "r repeats": r,
            "n_test": n_test, "n_train": n_train,
            "Correction factor": round(factor, 6),
            "Source A": source[a], "Source B": source[b],
            "Note": note,
        })
    return pd.DataFrame(rows)


# --------------------------------------------------------------------- main
def _fmt_nums(values):
    return "{" + ", ".join(v if isinstance(v, str) else f"{v:g}"
                           for v in values) + "}"


def _print_grids(specs):
    print("\n  Grids (first maximum in grid order wins ties):")
    for name in MODEL_ORDER:
        for d in specs[name]["dims"]:
            grid = specs[name]["grid"](d)
            cs = sorted({float(p["C"]) for p in grid})
            text = f"C in {_fmt_nums(cs)}"
            if "gamma" in grid[0]:
                uniq = list(dict.fromkeys(p["gamma"] for p in grid))
                text += f" x gamma in {_fmt_nums(uniq)}"
            print(f"    {name:20s} d={d:<2d}: {len(grid)} configs = {text}")


def _print_pick_highlights(pick_df, specs):
    print("\n  Selected-configuration highlights (counts over the outer folds):")
    for name in MODEL_ORDER:
        for d in specs[name]["dims"]:
            g = pick_df[(pick_df["Model"] == name) & (pick_df["d"] == d)]
            vc = g["Selected"].value_counts()
            c_vc = g["Selected C"].value_counts()
            print(f"    {name:20s} d={d:<2d}: "
                  + "; ".join(f"{k} x{v}" for k, v in vc.items()))
            print(f"    {'':20s}   C counts: "
                  + "; ".join(f"{k:g} x{v}" for k, v in c_vc.items())
                  + f"   | mean inner-val acc "
                  f"{g['Inner val mean (%)'].mean():.2f}%")


def _write(pred_df, pick_df, results_df, var_df, inf_df):
    pred_df[PRED_COLS].to_csv(PREDICTIONS_PATH, index=False)
    pick_df[PICK_COLS].to_csv(PICKS_PATH, index=False)
    results_df[RESULT_COLS].to_csv(RESULTS_PATH, index=False)
    inf_df.to_csv(INFERENCE_PATH, index=False)
    var_df.to_csv(VARIANCE_PATH, index=False)


def _sort_frames(pred_df, pick_df, results_df):
    order = {m: i for i, m in enumerate(MODEL_ORDER)}
    pred_df = (pred_df.assign(_o=pred_df["Model"].map(order))
               .sort_values(["_o", "d", "Seed", "Fold", "Sample index"])
               .drop(columns="_o").reset_index(drop=True))
    pick_df = (pick_df.assign(_o=pick_df["Model"].map(order))
               .sort_values(["_o", "d", "Seed", "Fold"])
               .drop(columns="_o").reset_index(drop=True))
    results_df = (results_df.assign(_o=results_df["Model"].map(order))
                  .sort_values(["_o", "d"]).drop(columns="_o")
                  .reset_index(drop=True))
    return pred_df, pick_df, results_df


def run(smoke=False):
    t_all = time.perf_counter()
    seeds = list(SEEDS[:1]) if smoke else list(SEEDS)
    X, y = data.load_raw()
    split = data.make_split(X, y)
    Xr, yr = split.X_train_raw, split.y_train
    print(config.SEP)
    print("  PCA DIMENSION SWEEP - d = 6 / 10 / 15 (PCA) and 60 (no PCA)")
    print(config.SEP)
    print(f"  {len(yr)} training samples ({int((yr == 1).sum())} M / "
          f"{int((yr == -1).sum())} R); outer {config.N_SPLITS}-fold, seeds "
          f"{seeds[0]}..{seeds[-1]}; inner {config.INNER_SPLITS}-fold seed "
          f"{config.INNER_SEED}; 63 holdout samples not used.")
    if smoke:
        print("  SMOKE MODE: 1 seed, nothing is written.")

    print("\n  VALIDATION 1-2: general analytic statevector")
    state_checks = validate_state_backend()
    print("\n  Grid provenance:")
    _grid_provenance()
    specs = model_specs()
    if set(JOBS) != {(n, d) for n in MODEL_ORDER for d in specs[n]["dims"]}:
        raise RuntimeError("JOBS does not cover every (model, d) exactly")
    _print_grids(specs)

    var_df = variance_table(Xr)
    print("\n  PCA explained variance (145 training samples, descriptive only):")
    got6 = float(var_df.loc[var_df["d"] == 6, "Sum explained variance (%)"].iloc[0])
    for r in var_df.to_dict("records"):
        print(f"    d={r['d']:<2d} sum = {r['Sum explained variance (%)']:.4f}%")
    print(f"    d=6 vs config.PCA_VARIANCE_EXPECTED "
          f"{config.PCA_VARIANCE_EXPECTED}: "
          f"{'matches' if abs(got6 - config.PCA_VARIANCE_EXPECTED) <= 0.01 else 'DIFFERS'}"
          f" (|diff| {abs(got6 - config.PCA_VARIANCE_EXPECTED):.4f})")

    print(f"\n  VALIDATION 3 + SWEEP ({len(JOBS)} model x d combinations)")
    pred_rows, pick_rows, results = [], [], []
    for name, d in JOBS:
        spec = specs[name]
        t0 = time.perf_counter()
        ref_runtime = np.nan
        if spec["kind"] == "quantum" and d == 6:
            p_rows, k_rows, ref = _reuse_quantum_d6(seeds)
            pred_rows.extend(p_rows)
            pick_rows.extend(k_rows)
            ref_runtime = ref["runtime"]
            acc = _fold_table(pd.DataFrame(p_rows, columns=PRED_COLS))
            per_seed = _per_seed_means(acc, name, d, seeds)
            runtime, source = 0.0, SOURCE_REUSED
            for s, m in zip(seeds, per_seed):
                print(f"  {name:20s} d={d:<2d} seed={s}  {m:6.2f}  folds="
                      f"{[round(acc[(name, d, int(s), f)], 2) for f in range(config.N_SPLITS)]}"
                      f"  (reused)", flush=True)
        else:
            source = SOURCE_COMPUTED
            per_seed = []
            for seed in seeds:
                t_seed = time.perf_counter()
                k_s, p_s = run_partition(name, spec, d, Xr, yr, seed)
                acc_s = _fold_table(pd.DataFrame(p_s, columns=PRED_COLS))
                folds = [acc_s[(name, int(d), int(seed), f)]
                         for f in range(config.N_SPLITS)]
                per_seed.append(float(np.mean(folds)))
                pred_rows.extend(p_s)
                pick_rows.extend(k_s)
                print(f"  {name:20s} d={d:<2d} seed={seed}  {per_seed[-1]:6.2f}"
                      f"  folds={[round(v, 2) for v in folds]}  picks="
                      f"{[r['Selected'] for r in k_s]}  "
                      f"({time.perf_counter() - t_seed:.1f}s)", flush=True)
            runtime = time.perf_counter() - t0

        mean = float(np.mean(per_seed))
        sd = float(np.std(per_seed))
        row = {
            "Model": name, "d": int(d), "Input": input_label(d),
            "Mean across seeds (%)": round(mean, 4),
            "SD across seeds (%)": round(sd, 4),
            "Min (%)": round(float(np.min(per_seed)), 4),
            "Max (%)": round(float(np.max(per_seed)), 4),
            "Per-seed means": str([round(float(v), 4) for v in per_seed]),
            "N seeds": len(seeds), "Runtime (s)": round(float(runtime), 1),
            "Source": source, "Reused runtime (s)": ref_runtime,
        }
        _attach_reproduction(row, name, d, mean, sd, smoke)
        if spec["kind"] == "quantum":
            _attach_state_checks(row, d, state_checks)
        results.append({col: row.get(col, np.nan) for col in RESULT_COLS})
        print(f"  => {name:20s} d={d:<2d} {mean:6.2f} +/- {sd:4.2f}  "
              f"[{np.min(per_seed):.2f}, {np.max(per_seed):.2f}]  "
              f"({runtime:.1f}s, {source})\n", flush=True)
        if not smoke:
            # Incremental writes: usable artifacts if the run is interrupted.
            pred_df, pick_df, results_df = _sort_frames(
                pd.DataFrame(pred_rows, columns=PRED_COLS),
                pd.DataFrame(pick_rows, columns=PICK_COLS),
                pd.DataFrame(results, columns=RESULT_COLS))
            pred_df[PRED_COLS].to_csv(PREDICTIONS_PATH, index=False)
            pick_df[PICK_COLS].to_csv(PICKS_PATH, index=False)
            results_df[RESULT_COLS].to_csv(RESULTS_PATH, index=False)
            var_df.to_csv(VARIANCE_PATH, index=False)

    # ------------------------------------------------------------ assemble
    pred_df, pick_df, results_df = _sort_frames(
        pd.DataFrame(pred_rows, columns=PRED_COLS),
        pd.DataFrame(pick_rows, columns=PICK_COLS),
        pd.DataFrame(results, columns=RESULT_COLS))

    print(config.SEP)
    print("  FINAL VALIDATION")
    print(config.SEP)
    _validate_predictions(pred_df, seeds)
    acc = _fold_table(pred_df)
    worst = _check_picks_consistency(pick_df, acc)
    print(f"  OK picks: fold accuracies equal those recomputed from the "
          f"predictions (max |diff| computed {worst[SOURCE_COMPUTED]:.1e}, "
          f"reused {worst[SOURCE_REUSED]:.1e}; reused values are stored "
          f"rounded to 2 decimals).")
    check = []
    for r in results_df.to_dict("records"):
        ps = _per_seed_means(acc, r["Model"], r["d"], seeds)
        check.append(abs(np.mean(ps) - r["Mean across seeds (%)"]))
        check.append(abs(np.std(ps) - r["SD across seeds (%)"]))
    if max(check) > 1e-3:
        raise RuntimeError(f"results table disagrees with predictions: {max(check)}")
    print(f"  OK results table: every (model, d) mean and SD recomputed from "
          f"the final prediction table (max |diff| {max(check):.1e}; stored "
          f"rounded to 4 decimals).")

    inf_df = inference_table(pred_df, seeds)

    print(f"\n  RESULTS (mean +/- SD over {len(seeds)} partition means, %)")
    show = results_df[["Model", "d", "Input", "Mean across seeds (%)",
                       "SD across seeds (%)", "Min (%)", "Max (%)",
                       "Runtime (s)", "Source"]].copy()
    for col in ("Mean across seeds (%)", "SD across seeds (%)", "Min (%)",
                "Max (%)"):
        show[col] = show[col].round(2)
    print(show.to_string(index=False))

    print(f"\n  INFERENCE (corrected resampled t-test, {config.N_SPLITS} x "
          f"{len(seeds)} fold differences)")
    ishow = inf_df[["Comparison", "Mean diff (pp)", "Corrected SE (pp)", "t",
                    "df", "p raw", "CI low (pp)", "CI high (pp)"]].copy()
    print(ishow.to_string(index=False,
                          formatters={"p raw": lambda p: f"{p:.4g}"}))

    print("\n  PCA EXPLAINED VARIANCE (145 training samples)")
    print(var_df.drop(columns=["Note"]).to_string(index=False))

    _print_pick_highlights(pick_df, specs)

    if smoke:
        print("\n  SMOKE MODE: no file written.")
    else:
        _write(pred_df, pick_df, results_df, var_df, inf_df)
        print(f"\n  -> {PREDICTIONS_PATH}")
        print(f"  -> {RESULTS_PATH}")
        print(f"  -> {PICKS_PATH}")
        print(f"  -> {VARIANCE_PATH}")
        print(f"  -> {INFERENCE_PATH}")
    print(f"\n  TOTAL runtime: {time.perf_counter() - t_all:.1f} s")
    print(config.SEP)
    return results_df, inf_df


def inference_only():
    """Rebuild the inference CSV from the saved prediction table (no rerun)."""
    pred = pd.read_csv(PREDICTIONS_PATH)
    seeds = sorted(int(v) for v in pred["Seed"].unique())
    inf_df = inference_table(pred, seeds)
    inf_df.to_csv(INFERENCE_PATH, index=False)
    show = inf_df[["Family", "Comparison", "Mean diff (pp)", "Corrected SE (pp)",
                   "t", "df", "p raw", "CI low (pp)", "CI high (pp)"]]
    print(show.to_string(index=False,
                         formatters={"p raw": lambda p: f"{p:.4g}"}))
    print()
    print(f"  -> {INFERENCE_PATH}")


def main():
    parser = argparse.ArgumentParser(
        description="PCA dimension sweep (6/10/15 components, 60-D no PCA) "
                    "under the clean nested protocol.")
    parser.add_argument("--smoke", action="store_true",
                        help="run seed 42 only and write nothing")
    parser.add_argument("--inference-only", action="store_true",
                        help="rebuild the inference CSV from the saved "
                             "predictions without rerunning the sweep")
    args = parser.parse_args()
    if args.inference_only:
        inference_only()
        return
    run(smoke=args.smoke)


if __name__ == "__main__":
    main()
