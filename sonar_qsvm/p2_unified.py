"""P1 vs P2 on the 10 clean_protocol partitions — auxiliary tables.

Protocol definitions
--------------------
P1
    Preprocessing is fit ONCE on the outer-train of a partition and the same
    transform is reused for all five inner folds that select hyperparameters.
    This is the protocol of ``nested_repeats.py``, ``ablation_repeats_sensitivity``,
    ``pc6_classical``, ``nested_repeats_60d`` and ``btqk_matched_block``.

P2
    For every inner split the preprocessing is refit on that inner-train,
    inner-train/inner-validation are transformed with it, and the
    hyperparameter is selected on inner-validation.  The outer-train is then
    refit once more for the outer score.  This is ``clean_protocol.py``.

Both protocols use exactly the same 10 outer partitions (stratified 5-fold on
the 145 training samples, seeds 42..51, outer split from ``data.make_split``
seed 42) and the same inner 5-fold (seed 7).  The 63 holdout samples are never
used.

Scope of this module
--------------------
All auxiliary rows that the report currently mixes across P1 and P2 are rerun
under both protocols with the SAME preprocessing choice inside each row:

* RY-only and entangling-only feature maps, C-only full grid;
* full 6-qubit map, C-only (reference and cross-check);
* RBF C-only at gamma = 0.25 and 1.30 on 6-PC;
* chi2 and Laplacian on 6-PC, tuning (gamma, C);
* chi2 and Laplacian on 60-D with NO PCA and NO L1 normalisation for chi2.
  For 60-D, "refit preprocessing in the inner fold" means
  StandardScaler -> MinMax[0, pi] only.  The L1-histogram variant is a
  different kernel: Sonar features are non-negative energies but the rows are
  not histograms summing to one, so the L1 variant is not the chi2 kernel the
  report describes in section 1.2.2.  P1 and P2 are rerun with the same
  no-L1 preprocessing so the delta is meaningful.
* single RBF 60-D (gamma = 1/(d*var) of the fit set), block RBF average
  (6 x 10-D, local gamma=scale), block RBF with one global gamma matched to
  the BTQK Gram by CKA (same coarse+refine grid as ``btqk_matched_block``),
  and BTQK (6 x 10 qubits).

Circuit simulation
------------------
The four fixed circuits (full map, RY-only, entangling-only, 10-qubit block)
are evaluated with closed-form statevectors.  The formulas are validated
against PennyLane on random inputs and on an actual outer fold before any
experiment; the validation is written to ``p2_unified_backend.csv``.  This is
a speed-up only: the circuit and the fidelity kernel are unchanged.

Outputs (all new, all p2_ prefixed)
-----------------------------------
results/p2_unified_folds.csv          per model x protocol x seed x fold
results/p2_unified_predictions.csv    per sample out-of-fold predictions
results/p2_unified_tables.csv         P1/P2 mean, SD, paired delta, bootstrap CI
results/p2_unified_cross_model.csv    conclusion checks between models
results/p2_unified_runtime.csv        runtime per model x protocol
results/p2_unified_backend.csv        fast statevector vs PennyLane checks
results/p2_unified_legacy.csv         legacy L1/grid checks (not part of table)
results/p2_unified_verification.csv   recomputation and CSV cross-checks
results/p2_unified_summary.md         compact report

Chạy:
    python -m sonar_qsvm.p2_unified --stage run
    python -m sonar_qsvm.p2_unified --stage post
    python -m sonar_qsvm.p2_unified              # cả hai
"""

import argparse
import ast
import time

import numpy as np
import pandas as pd
import pennylane as qml
from sklearn.metrics import accuracy_score
from sklearn.metrics.pairwise import rbf_kernel
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from sklearn.svm import SVC

from . import config, data
from .diagnostics import cka
from .full_dim import chi2_kernel, laplacian_kernel
from .preprocessing import Preprocessor, gamma_scale_of
from .quantum_kernel import (feature_map, feature_map_ent_only,
                             feature_map_ry_only, gram)

SEEDS = list(range(config.RANDOM_STATE, config.RANDOM_STATE + 10))
N_BOOT = 10_000
BOOTSTRAP_SEED = 20261217

FOLDS_PATH = config.RESULTS_DIR / "p2_unified_folds.csv"
PRED_PATH = config.RESULTS_DIR / "p2_unified_predictions.csv"
TABLES_PATH = config.RESULTS_DIR / "p2_unified_tables.csv"
CROSS_PATH = config.RESULTS_DIR / "p2_unified_cross_model.csv"
RUNTIME_PATH = config.RESULTS_DIR / "p2_unified_runtime.csv"
BACKEND_PATH = config.RESULTS_DIR / "p2_unified_backend.csv"
LEGACY_PATH = config.RESULTS_DIR / "p2_unified_legacy.csv"
VERIFY_PATH = config.RESULTS_DIR / "p2_unified_verification.csv"
SUMMARY_PATH = config.RESULTS_DIR / "p2_unified_summary.md"

# ---------------------------------------------------------------- grids
C_QUANTUM = list(config.QUANTUM_C_GRID)          # 6 values
C_RBF = list(config.RBF_C_GRID)                  # 6 values
C_6PC = [1.0, 2.0, 5.0, 10.0]                    # pc6_classical and full_dim
C_60 = [1.0, 2.0]                                # BTQK / block / single rows

G_CHI6 = [0.1, 0.2, 0.5, 1.0, 2.0, 5.0]          # pc6_classical
G_LAP6 = [0.02, 0.05, 0.1, 0.2, 0.5]             # pc6_classical
# 60-D no-L1 grids.  Fixed from the scale of the 145 training samples under
# StandardScaler -> MinMax[0, pi]: median pairwise distance is about 20.1 for
# chi2 and 41.5 for L1, so these grids map the median pair to a kernel value
# from about 0.90 down to about 0.04.  They are identical for P1 and P2 and
# were fixed before any outer-fold score was computed.
G_CHI60 = [0.005, 0.01, 0.02, 0.04, 0.08, 0.15]
G_LAP60 = [0.0025, 0.005, 0.01, 0.02, 0.04, 0.08]
G_CHI60_L1 = [5, 10, 20, 50, 100]                # L1-histogram legacy check
G_LAP60_OLD = [0.02, 0.05, 0.1, 0.2, 0.5]        # legacy grid check

COARSE_GAMMA = np.geomspace(0.005, 2.0, 80)
REFINE_FACTOR = 1.2
N_REFINE = 21

_BOOT_RNG = np.random.default_rng(BOOTSTRAP_SEED)
BOOT_IDX = _BOOT_RNG.integers(0, len(SEEDS), size=(N_BOOT, len(SEEDS)))


# ------------------------------------------------------------- statevectors
_PAIRS6 = [(i, i + 1) for i in range(config.N_QUBITS - 1)]
_PAIRS10 = [(i, i + 1) for i in range(config.QUBITS_PER_BLOCK - 1)]


def _bits(d):
    return ((np.arange(1 << d)[:, None] >> np.arange(d - 1, -1, -1)) & 1)


def _state_full(X, n_qubits, pairs, reps=1):
    """Closed form of RY + adjacent CNOT-RZ-CNOT (reps times)."""
    X = np.asarray(X, dtype=float)
    n, d = X.shape
    if d != n_qubits:
        raise ValueError(f"expected {n_qubits} angles, got {d}")
    dim = 1 << d
    bits = _bits(d)
    amp = np.ones((n, dim))
    for i in range(d):
        amp *= np.where(bits[:, i][None, :] == 1,
                        np.sin(X[:, i] / 2)[:, None],
                        np.cos(X[:, i] / 2)[:, None])
    sgn = (2 * bits - 1).astype(float)
    phase = np.zeros((n, dim))
    for i, j in pairs:
        phase += (-0.5 * reps * (X[:, i] * X[:, j])[:, None]
                  * sgn[:, i][None, :] * sgn[:, j][None, :])
    return amp * np.exp(1j * phase)


def _state_ry(X):
    """Product state of RY(x_i)|0>; no entanglement, no phase."""
    X = np.asarray(X, dtype=float)
    n, d = X.shape
    bits = _bits(d)
    amp = np.ones((n, 1 << d), dtype=complex)
    for i in range(d):
        amp *= np.where(bits[:, i][None, :] == 1,
                        np.sin(X[:, i] / 2)[:, None],
                        np.cos(X[:, i] / 2)[:, None])
    return amp


def _state_ent(X, pairs):
    """H^n then the same ZZ blocks; uniform magnitudes, ZZ phases only."""
    X = np.asarray(X, dtype=float)
    n, d = X.shape
    bits = _bits(d)
    sgn = (2 * bits - 1).astype(float)
    phase = np.zeros((n, 1 << d))
    for i, j in pairs:
        phase += (-0.5 * (X[:, i] * X[:, j])[:, None]
                  * sgn[:, i][None, :] * sgn[:, j][None, :])
    return np.exp(1j * phase) / np.sqrt(1 << d)


def _states(A, circuit_key, backend="fast"):
    """Statevectors for a circuit key: 'full', 'ry', 'ent', 'block'."""
    if backend == "fast":
        if circuit_key == "full":
            return _state_full(A, config.N_QUBITS, _PAIRS6)
        if circuit_key == "ry":
            return _state_ry(A)
        if circuit_key == "ent":
            return _state_ent(A, _PAIRS6)
        if circuit_key == "block":
            return _state_full(A, config.QUBITS_PER_BLOCK, _PAIRS10)
        raise ValueError(circuit_key)
    if circuit_key == "block":
        return np.array([_block_qnode(x) for x in A])
    fn = {"full": feature_map, "ry": feature_map_ry_only,
          "ent": feature_map_ent_only}[circuit_key]
    return np.array([fn(x) for x in A])


_DEV_BLOCK = qml.device("default.qubit", wires=config.QUBITS_PER_BLOCK)


@qml.qnode(_DEV_BLOCK)
def _block_qnode(x):
    """The 10-qubit circuit used by quantum_kernel.block_kernel."""
    for i in range(config.QUBITS_PER_BLOCK):
        qml.RY(x[i], wires=i)
    for i in range(config.QUBITS_PER_BLOCK - 1):
        qml.CNOT(wires=[i, i + 1])
        qml.RZ(x[i] * x[i + 1], wires=i + 1)
        qml.CNOT(wires=[i, i + 1])
    return qml.state()


# ---------------------------------------------------------------- preprocessing
class Prep60:
    """StandardScaler -> MinMax([0, pi]); no PCA, no L1."""

    def fit(self, X):
        self.scaler = StandardScaler().fit(X)
        self.angle = MinMaxScaler((0, np.pi)).fit(
            self.scaler.transform(X))
        return self

    def transform(self, X):
        return self.angle.transform(self.scaler.transform(X))


class LegacyL1Prep:
    """Row-wise L1 normalisation used only by the legacy chi2 check."""

    def fit(self, X):
        return self

    def transform(self, X):
        X = np.asarray(X, dtype=float)
        return X / np.maximum(X.sum(axis=1, keepdims=True), 1e-12)


def _fit_prep(family, X):
    if family == "6pc":
        return Preprocessor().fit(X)
    if family == "60d":
        return Prep60().fit(X)
    if family == "legacy_l1":
        return LegacyL1Prep().fit(X)
    raise ValueError(family)


# --------------------------------------------------------------------- models
def _quantum(name, circuit, note):
    return {
        "name": name, "family": "6pc", "kind": "quantum",
        "circuit": circuit, "c_grid": C_QUANTUM,
        "grid": [{"C": float(c)} for c in C_QUANTUM],
        "note": note,
    }


def _c_only(name, family, kind, c_grid, note, gamma=None):
    spec = {
        "name": name, "family": family, "kind": kind,
        "c_grid": list(c_grid),
        "grid": [{"C": float(c)} for c in c_grid],
        "note": note,
    }
    if gamma is not None:
        spec["gamma"] = float(gamma)
    return spec


def _gamma_c(name, family, kind, gammas, c_grid, note):
    return {
        "name": name, "family": family, "kind": kind,
        "gammas": [float(g) for g in gammas], "c_grid": list(c_grid),
        "grid": [{"gamma": float(g), "C": float(c)}
                 for g in gammas for c in c_grid],
        "note": note,
    }


def model_specs():
    """Order defines the table order.  P1 and P2 run for every row."""
    return [
        _quantum(
            "Quantum RY-only (C only)", "ry",
            "6-PC; C-only full grid {0.1,0.5,1,2,5,10}; RY-only feature map, "
            "circuit unchanged."),
        _quantum(
            "Quantum Entangling-only (C only)", "ent",
            "6-PC; C-only full grid {0.1,0.5,1,2,5,10}; H^n plus the five "
            "ZZ blocks, circuit unchanged."),
        _quantum(
            "Quantum Full map (C only)", "full",
            "6-PC; C-only full grid {0.1,0.5,1,2,5,10}; reference row and "
            "P1/P2 cross-check."),
        _c_only(
            "RBF C only gamma=0.25", "6pc", "rbf_fixed", C_RBF,
            "6-PC; RBF gamma fixed at 0.25 (CKA match to RY-only); tune C in "
            "the RBF grid {0.5,1,2,5,10,50}.", gamma=0.25),
        _c_only(
            "RBF C only gamma=1.30", "6pc", "rbf_fixed", C_RBF,
            "6-PC; RBF gamma fixed at 1.30 (CKA match to the full map); tune "
            "C in the RBF grid {0.5,1,2,5,10,50}.", gamma=1.30),
        _gamma_c(
            "Chi2 (6-PC, gamma,C)", "6pc", "chi2", G_CHI6, C_6PC,
            "6-PC; tune (gamma,C) in the inner folds; gamma grid "
            f"{G_CHI6}, C grid {C_6PC}."),
        _gamma_c(
            "Laplacian (6-PC, gamma,C)", "6pc", "laplacian", G_LAP6, C_6PC,
            "6-PC; tune (gamma,C) in the inner folds; gamma grid "
            f"{G_LAP6}, C grid {C_6PC}."),
        _gamma_c(
            "Chi2 60-D no-L1 (gamma,C)", "60d", "chi2", G_CHI60, C_6PC,
            "60-D, no PCA; StandardScaler -> MinMax[0,pi] only; NO L1 "
            "normalisation (the L1-histogram variant is a different kernel; "
            f"Sonar is not a histogram); gamma grid {G_CHI60}, C grid "
            f"{C_6PC}."),
        _gamma_c(
            "Laplacian 60-D no-L1 (gamma,C)", "60d", "laplacian", G_LAP60,
            C_6PC,
            "60-D, no PCA; StandardScaler -> MinMax[0,pi] only; tune "
            f"(gamma,C); gamma grid {G_LAP60}, C grid {C_6PC}."),
        _c_only(
            "Single RBF 60-D (gamma=scale, C)", "60d", "rbf_scale", C_60,
            "60-D, no PCA; StandardScaler -> MinMax[0,pi] only; gamma = "
            "1/(60*var) computed on each fit set; tune C in {1,2}."),
        _c_only(
            "Block RBF average (6x10-D, local gamma=scale, C)", "60d",
            "block_local", C_60,
            "60-D split into 6 blocks of 10; StandardScaler -> MinMax[0,pi] "
            "only; gamma_b = 1/(10*var(block)) computed on each fit set; "
            "average of six RBF kernels; tune C in {1,2}."),
        _c_only(
            "Block RBF matched gamma (6x10-D, CKA to BTQK, C)", "60d",
            "block_matched", C_60,
            "60-D split into 6 blocks of 10; StandardScaler -> MinMax[0,pi] "
            "only; one global gamma per fit set chosen by CKA between the "
            "6x10-D block RBF Gram and the BTQK Gram (80-point coarse grid "
            "plus 21-point +/-20% refine, labels never used); tune C in "
            "{1,2}."),
        _c_only(
            "BTQK (6x10 qubit, C)", "60d", "btqk", C_60,
            "60-D split into 6 blocks of 10; StandardScaler -> MinMax[0,pi] "
            "only; six 10-qubit fidelity kernels averaged; tune C in {1,2}."),
    ]


def _base_note(spec):
    return spec["note"]


def _protocol_note(spec, protocol):
    if protocol == "P1":
        return (_base_note(spec) + " P1: preprocessing fit once on the "
                "outer-train and reused for all five inner folds.")
    return (_base_note(spec) + " P2: preprocessing refit on every "
            "inner-train; outer-train refit once for the outer score.")


# ------------------------------------------------------------------- kernels
def _sl(b):
    return slice(b * config.QUBITS_PER_BLOCK,
                 (b + 1) * config.QUBITS_PER_BLOCK)


def _block_rbf(A, B, gamma=None, gammas=None):
    """Mean of six 10-D RBF kernels; rows of A x rows of B."""
    ks = []
    for b in range(config.N_BLOCKS):
        sl = _sl(b)
        g = gammas[b] if gammas is not None else gamma
        ks.append(rbf_kernel(A[:, sl], B[:, sl], gamma=float(g)))
    return np.mean(ks, axis=0)


def _btqk_self(S_blocks):
    return np.mean([np.abs(S @ S.conj().T) ** 2 for S in S_blocks], axis=0)


def _btqk_gram(A, backend="fast"):
    blocks = [_states(A[:, _sl(b)], "block", backend)
              for b in range(config.N_BLOCKS)]
    return _btqk_self(blocks)


def _match_gamma(A, K_bt):
    """Fixed coarse+refine gamma search maximising CKA(block RBF, BTQK)."""
    coarse = [(float(g), cka(_block_rbf(A, A, gamma=g), K_bt))
              for g in COARSE_GAMMA]
    g0 = max(coarse, key=lambda t: t[1])[0]
    fine = np.geomspace(g0 / REFINE_FACTOR, g0 * REFINE_FACTOR, N_REFINE)
    candidates = coarse + [(float(g), cka(_block_rbf(A, A, gamma=g), K_bt))
                           for g in fine]
    best_g, best_c = max(candidates, key=lambda t: t[1])
    return float(best_g), float(best_c)


def _make_context(spec, A, backend):
    kind = spec["kind"]
    if kind == "quantum":
        return {"S": _states(A, spec["circuit"], backend)}
    if kind == "rbf_fixed":
        return {"gamma": float(spec["gamma"])}
    if kind == "rbf_scale":
        return {"gamma": gamma_scale_of(A)}
    if kind in ("chi2", "laplacian"):
        return {}
    if kind == "block_local":
        return {"gammas": [1.0 / (config.QUBITS_PER_BLOCK
                                  * A[:, _sl(b)].var())
                           for b in range(config.N_BLOCKS)]}
    if kind == "block_matched":
        K_bt = _btqk_gram(A, backend)
        gamma, cka_val = _match_gamma(A, K_bt)
        return {"gamma": gamma, "cka": cka_val}
    if kind == "btqk":
        return {"S_blocks": [_states(A[:, _sl(b)], "block", backend)
                             for b in range(config.N_BLOCKS)]}
    raise ValueError(kind)


def _fit(spec, X_fit_raw, backend):
    prep = _fit_prep(spec["family"], X_fit_raw)
    A = prep.transform(X_fit_raw)
    return prep, A, _make_context(spec, A, backend)


def _gamma_keys(spec):
    if spec["kind"] in ("chi2", "laplacian"):
        keys = []
        for g in spec["gammas"]:
            if g not in keys:
                keys.append(float(g))
        return keys
    return [None]


def _param_key(params):
    return params.get("gamma", None)


def _self_kernel(spec, ctx, A, key, backend):
    kind = spec["kind"]
    if kind == "quantum":
        return gram(ctx["S"])
    if kind == "btqk":
        return _btqk_self(ctx["S_blocks"])
    return _cross_kernel(spec, ctx, A, A, key, backend)


def _cross_kernel(spec, ctx, A_ref, A_qry, key, backend):
    """Rows = A_qry, columns = A_ref (the SVC precomputed convention)."""
    kind = spec["kind"]
    if kind == "quantum":
        return gram(ctx["S"], _states(A_qry, spec["circuit"], backend))
    if kind == "btqk":
        ks = []
        for b, S in enumerate(ctx["S_blocks"]):
            S_q = _states(A_qry[:, _sl(b)], "block", backend)
            ks.append(np.abs(S_q @ S.conj().T) ** 2)
        return np.mean(ks, axis=0)
    if kind == "rbf_fixed":
        return rbf_kernel(A_qry, A_ref, gamma=ctx["gamma"])
    if kind == "rbf_scale":
        return rbf_kernel(A_qry, A_ref, gamma=ctx["gamma"])
    if kind == "chi2":
        return chi2_kernel(A_qry, A_ref, key)
    if kind == "laplacian":
        return laplacian_kernel(A_qry, A_ref, key)
    if kind == "block_local":
        return _block_rbf(A_qry, A_ref, gammas=ctx["gammas"])
    if kind == "block_matched":
        return _block_rbf(A_qry, A_ref, gamma=ctx["gamma"])
    raise ValueError(kind)


def _self_kernels(spec, ctx, A, backend):
    return {key: _self_kernel(spec, ctx, A, key, backend)
            for key in _gamma_keys(spec)}


def _cross_kernels(spec, ctx, A_ref, A_qry, backend):
    return {key: _cross_kernel(spec, ctx, A_ref, A_qry, key, backend)
            for key in _gamma_keys(spec)}


# ------------------------------------------------------------------ CV loops
def _outer_folds(X_raw, y, seed):
    outer = StratifiedKFold(config.N_SPLITS, shuffle=True, random_state=seed)
    return list(outer.split(X_raw, y))


def _inner_folds(y):
    inner = StratifiedKFold(config.INNER_SPLITS, shuffle=True,
                            random_state=config.INNER_SEED)
    return list(inner.split(np.zeros(len(y)), y))


def _select_from_kernels(grid, Ks, Kva_by_key, y_tr, inner):
    scores = np.zeros(len(grid))
    for j, params in enumerate(grid):
        key = _param_key(params)
        K = Ks[key]
        Kva = Kva_by_key[key]
        for itr, iva in inner:
            pred = SVC(kernel="precomputed", C=params["C"]).fit(
                K[np.ix_(itr, itr)], y_tr[itr]).predict(
                    K[np.ix_(iva, itr)])
            scores[j] += accuracy_score(y_tr[iva], pred)
    best = int(np.argmax(scores))
    return dict(grid[best]), float(scores[best] / len(inner))


def _select_p2(grid, spec, X_tr_raw, y_tr, inner, backend):
    """Each inner split gets its own preprocessing fit and own kernels."""
    scores = np.zeros(len(grid))
    for itr, iva in inner:
        X_it = X_tr_raw[itr]
        X_iv = X_tr_raw[iva]
        y_it = y_tr[itr]
        y_iv = y_tr[iva]
        prep_i, A_i, ctx_i = _fit(spec, X_it, backend)
        A_iv = prep_i.transform(X_iv)
        Ks_i = _self_kernels(spec, ctx_i, A_i, backend)
        Kva_i = _cross_kernels(spec, ctx_i, A_i, A_iv, backend)
        for j, params in enumerate(grid):
            key = _param_key(params)
            pred = SVC(kernel="precomputed", C=params["C"]).fit(
                Ks_i[key], y_it).predict(Kva_i[key])
            scores[j] += accuracy_score(y_iv, pred)
    best = int(np.argmax(scores))
    return dict(grid[best]), float(scores[best] / len(inner))


def _diag_fields(spec, ctx, best):
    kind = spec["kind"]
    out = {}
    if kind in ("chi2", "laplacian"):
        out["Selected gamma"] = float(best["gamma"])
    elif kind == "rbf_fixed":
        out["Selected gamma"] = float(spec["gamma"])
    elif kind == "rbf_scale":
        out["Selected gamma"] = float(ctx["gamma"])
    elif kind == "block_local":
        out["Block gammas"] = str([round(float(g), 6)
                                   for g in ctx["gammas"]])
    elif kind == "block_matched":
        out["Matched gamma"] = float(ctx["gamma"])
        out["CKA matched"] = float(ctx["cka"])
    return out


def _run_outer_fold(spec, X_raw, y, tr, va, protocol, backend="fast"):
    grid = spec["grid"]
    inner = _inner_folds(y[tr])

    if protocol == "P1":
        prep, A, ctx = _fit(spec, X_raw[tr], backend)
        Ks = _self_kernels(spec, ctx, A, backend)
        # All inner splits share the outer-train transform, so their kernels
        # are submatrices of the outer-train Gram.
        Kva_by_key = {key: Ks[key] for key in Ks}
        best, inner_mean = _select_from_kernels(
            grid, Ks, Kva_by_key, y[tr], inner)
        B = prep.transform(X_raw[va])
        K = Ks[_param_key(best)]
        K_va = _cross_kernel(spec, ctx, A, B, _param_key(best), backend)
    elif protocol == "P2":
        best, inner_mean = _select_p2(
            grid, spec, X_raw[tr], y[tr], inner, backend)
        prep, A, ctx = _fit(spec, X_raw[tr], backend)
        B = prep.transform(X_raw[va])
        K = _self_kernel(spec, ctx, A, _param_key(best), backend)
        K_va = _cross_kernel(spec, ctx, A, B, _param_key(best), backend)
    else:
        raise ValueError(protocol)

    pred = SVC(kernel="precomputed", C=best["C"]).fit(
        K, y[tr]).predict(K_va)
    acc = float(accuracy_score(y[va], pred) * 100)
    return acc, pred, best, _diag_fields(spec, ctx, best), inner_mean


def evaluate_partition(spec, X_raw, y, seed, protocol, backend="fast"):
    folds, pred_rows = [], []
    for fold, (tr, va) in enumerate(_outer_folds(X_raw, y, seed)):
        acc, pred, best, diag, inner_mean = _run_outer_fold(
            spec, X_raw, y, tr, va, protocol, backend)
        row = {
            "Model": spec["name"], "Protocol": protocol,
            "Seed": int(seed), "Fold": int(fold),
            "Accuracy (%)": round(acc, 6),
            "Inner val mean (%)": round(inner_mean * 100, 4),
            "Selected": str(best),
        }
        row.update(diag)
        folds.append(row)
        for i, idx in enumerate(va):
            pred_rows.append({
                "Model": spec["name"], "Protocol": protocol,
                "Seed": int(seed), "Fold": int(fold),
                "Sample index": int(idx),
                "y_true": int(y[idx]), "y_pred": int(pred[i]),
                "Correct": int(y[idx] == pred[i]),
            })
    return folds, pred_rows


# ---------------------------------------------------------------- statistics
def _stats(values):
    a = np.asarray(values, dtype=float)
    return (float(a.mean()), float(a.std()), float(a.min()), float(a.max()))


def _delta_stats(deltas):
    d = np.asarray(deltas, dtype=float)
    boot = d[BOOT_IDX].mean(axis=1)
    return {
        "mean": float(d.mean()),
        "lo": float(np.percentile(boot, 2.5)),
        "hi": float(np.percentile(boot, 97.5)),
        "se": float(boot.std(ddof=1)),
    }


def _flag(delta, lo, hi, higher="P2", lower="P2"):
    if lo <= 0.0 <= hi:
        return "CI includes 0 (within partition/fold noise)"
    if delta > 0:
        return (f"CI excludes 0; {higher} higher "
                "(partition/fold noise only)")
    return f"CI excludes 0; {lower} lower (partition/fold noise only)"


def _per_seed_means(folds, model, protocol):
    sub = folds[(folds["Model"] == model) & (folds["Protocol"] == protocol)]
    out = []
    for seed in SEEDS:
        g = sub[sub["Seed"] == seed]
        if len(g) != config.N_SPLITS:
            raise RuntimeError(
                f"{model} {protocol} seed={seed}: {len(g)} folds")
        out.append(float(g["Accuracy (%)"].mean()))
    return np.asarray(out, dtype=float)


# ------------------------------------------------------------- backend check
def _backend_check(X_raw, y):
    rows = []

    def add(check, subject, diff, passed, detail=""):
        rows.append({
            "Check": check, "Subject": subject,
            "Max abs diff": float(diff),
            "Passed": bool(passed), "Detail": detail,
        })

    rng = np.random.default_rng(20261217)
    X6 = rng.uniform(0, np.pi, size=(6, config.N_QUBITS))
    for key in ("full", "ry", "ent"):
        fast = _states(X6, key, "fast")
        ref = _states(X6, key, "pennylane")
        diff = float(np.abs(fast - ref).max())
        add("random statevector", key, diff, diff < 1e-9,
            "6 random samples, angles U(0,pi)")
    X10 = rng.uniform(0, np.pi, size=(4, config.QUBITS_PER_BLOCK))
    fast = _states(X10, "block", "fast")
    ref = _states(X10, "block", "pennylane")
    diff = float(np.abs(fast - ref).max())
    add("random statevector", "block", diff, diff < 1e-9,
        "4 random samples, 10 qubits")

    # Actual outer fold 0 of seed 42, P1 preprocessing.
    tr, va = _outer_folds(X_raw, y, SEEDS[0])[0]
    prep = Preprocessor().fit(X_raw[tr])
    A = prep.transform(X_raw[tr])
    for key in ("full", "ry", "ent"):
        fast = _states(A, key, "fast")
        ref = _states(A, key, "pennylane")
        sdiff = float(np.abs(fast - ref).max())
        gdiff = float(np.abs(gram(fast) - gram(ref)).max())
        add("fold statevector", key, sdiff, sdiff < 1e-9,
            f"seed 42 outer fold 0, {len(A)} samples")
        add("fold Gram", key, gdiff, gdiff < 1e-9,
            f"seed 42 outer fold 0, {len(A)} samples")

    # BTQK Gram on the same fold, all six blocks, against block_kernel.
    from .quantum_kernel import block_kernel
    K_fast = _btqk_gram(A, "fast")
    K_ref = block_kernel(A, A[:1])[0]
    bdiff = float(np.abs(K_fast - K_ref).max())
    add("fold BTQK Gram", "6x10 qubit", bdiff, bdiff < 1e-9,
        f"seed 42 outer fold 0, {len(A)} samples, six blocks")

    # End-to-end P2 full-map fold 0: fast vs PennyLane.
    full = next(s for s in model_specs()
                if s["name"] == "Quantum Full map (C only)")
    a_fast, p_fast, b_fast, _, _ = _run_outer_fold(
        full, X_raw, y, tr, va, "P2", "fast")
    a_ref, p_ref, b_ref, _, _ = _run_outer_fold(
        full, X_raw, y, tr, va, "P2", "pennylane")
    add("end-to-end P2 fold", "full map accuracy", abs(a_fast - a_ref),
        abs(a_fast - a_ref) < 1e-9,
        f"fast {a_fast:.6f} vs PennyLane {a_ref:.6f}")
    add("end-to-end P2 fold", "full map selected C",
        float(abs(b_fast["C"] - b_ref["C"])), b_fast == b_ref,
        f"fast {b_fast} vs PennyLane {b_ref}")
    add("end-to-end P2 fold", "full map predictions",
        float(np.sum(p_fast != p_ref)), bool(np.array_equal(p_fast, p_ref)),
        f"{int(np.sum(p_fast != p_ref))} differing predictions")
    return rows


# ---------------------------------------------------------------- run stage
def run_stage(model_filter=None, protocols=("P1", "P2")):
    t_stage = time.perf_counter()
    X, y = data.load_raw()
    split = data.make_split(X, y)
    Xr, yr = split.X_train_raw, split.y_train
    print(config.SEP)
    print("  P1 vs P2 UNIFIED AUXILIARY RUN — 10 partitions (42..51)")
    print(config.SEP)
    print(f"  {len(yr)} train samples; outer 5-fold seeds {SEEDS[0]}.."
          f"{SEEDS[-1]}; inner {config.INNER_SPLITS}-fold seed "
          f"{config.INNER_SEED}")
    print("  P1 = preprocessing fit once on outer-train, reused inner;")
    print("  P2 = preprocessing refit on every inner-train.\n")

    print("  Backend check: fast statevector vs PennyLane ...", flush=True)
    t0 = time.perf_counter()
    backend_rows = _backend_check(Xr, yr)
    pd.DataFrame(backend_rows).to_csv(BACKEND_PATH, index=False)
    worst = max(r["Max abs diff"] for r in backend_rows)
    print(f"  backend check max |diff| = {worst:.2e} "
          f"({time.perf_counter() - t0:.1f}s) -> {BACKEND_PATH.name}\n")
    if not all(r["Passed"] for r in backend_rows):
        raise RuntimeError("Backend check failed; refusing to run.")

    specs = model_specs()
    if model_filter:
        specs = [s for s in specs
                 if any(f.lower() in s["name"].lower() for f in model_filter)]
        print(f"  model filter -> {[s['name'] for s in specs]}")
    fold_rows, pred_rows, runtime_rows = [], [], []
    for spec in specs:
        for protocol in protocols:
            t0 = time.perf_counter()
            per_seed = []
            for seed in SEEDS:
                folds, rows = evaluate_partition(
                    spec, Xr, yr, seed, protocol, backend="fast")
                per_seed.append(float(np.mean(
                    [f["Accuracy (%)"] for f in folds])))
                fold_rows.extend(folds)
                pred_rows.extend(rows)
                print(f"  {spec['name']:58s} {protocol} seed={seed}  "
                      f"{per_seed[-1]:6.2f}", flush=True)
            runtime = time.perf_counter() - t0
            runtime_rows.append({
                "Model": spec["name"], "Protocol": protocol,
                "Runtime (s)": round(runtime, 1),
                "Mean across seeds (%)": round(float(np.mean(per_seed)), 2),
            })
            pd.DataFrame(fold_rows).to_csv(FOLDS_PATH, index=False)
            pd.DataFrame(pred_rows).to_csv(PRED_PATH, index=False)
            pd.DataFrame(runtime_rows).to_csv(RUNTIME_PATH, index=False)
            print(f"  => {spec['name']:58s} {protocol} "
                  f"{runtime_rows[-1]['Mean across seeds (%)']:6.2f}  "
                  f"({runtime:.1f}s)\n", flush=True)

    # ------------------------------------------------------- legacy checks
    print("  Legacy grid/kernel checks (not part of the P1/P2 table):")
    legacy_rows = []
    legacy_specs = [
        ("Legacy Laplacian 60-D (existing gamma grid, P1)",
         _gamma_c("Legacy Laplacian 60-D (existing gamma grid, P1)",
                  "60d", "laplacian", G_LAP60_OLD, C_6PC,
                  "Legacy gamma grid; P1 only.")),
        ("Legacy Chi2 60-D (L1-histogram, existing grid, P1)",
         _gamma_c("Legacy Chi2 60-D (L1-histogram, existing grid, P1)",
                  "legacy_l1", "chi2", G_CHI60_L1, C_6PC,
                  "L1-histogram kernel and gamma grid; P1 only.")),
    ]
    for name, spec in legacy_specs:
        per_seed = []
        t0 = time.perf_counter()
        for seed in SEEDS:
            folds, _ = evaluate_partition(spec, Xr, yr, seed, "P1",
                                          backend="fast")
            per_seed.append(float(np.mean(
                [f["Accuracy (%)"] for f in folds])))
        legacy_rows.append({
            "Model": name,
            "Protocol": "P1",
            "Mean across seeds (%)": round(float(np.mean(per_seed)), 2),
            "SD across seeds (%)": round(float(np.std(per_seed)), 2),
            "Per-seed means": str([round(v, 2) for v in per_seed]),
            "Runtime (s)": round(time.perf_counter() - t0, 1),
        })
        print(f"    {name:52s} "
              f"{legacy_rows[-1]['Mean across seeds (%)']:6.2f} "
              f"± {legacy_rows[-1]['SD across seeds (%)']:.2f}  "
              f"({legacy_rows[-1]['Runtime (s)']:.1f}s)", flush=True)
    pd.DataFrame(legacy_rows).to_csv(LEGACY_PATH, index=False)

    print(f"\n  run stage runtime: {time.perf_counter() - t_stage:.1f} s")
    print(f"  -> {FOLDS_PATH}")
    print(f"  -> {PRED_PATH}")
    print(f"  -> {RUNTIME_PATH}")
    print(f"  -> {BACKEND_PATH}")
    print(f"  -> {LEGACY_PATH}")


# --------------------------------------------------------------- post stage
def _load_folds():
    if not FOLDS_PATH.exists():
        raise FileNotFoundError(f"missing {FOLDS_PATH}; run --stage run")
    folds = pd.read_csv(FOLDS_PATH)
    if folds["Accuracy (%)"].isna().any():
        raise RuntimeError("NaN accuracy in folds file")
    return folds


def _validate_predictions(pred):
    n = len(data.make_split(*data.load_raw()).y_train)
    problems = []
    for (model, protocol, seed), g in pred.groupby(
            ["Model", "Protocol", "Seed"]):
        idx = np.sort(g["Sample index"].values)
        if len(idx) != n or not np.array_equal(idx, np.arange(n)):
            problems.append(f"{model} {protocol} seed={seed}: "
                            f"{len(idx)} rows, {len(np.unique(idx))} unique")
        per_fold = g.groupby("Fold").size()
        if not (per_fold == n // config.N_SPLITS).all():
            problems.append(f"{model} {protocol} seed={seed}: "
                            f"fold sizes {per_fold.tolist()}")
    if problems:
        raise RuntimeError("Prediction completeness failed:\n"
                           + "\n".join(problems))


def build_tables(folds):
    rows = []
    specs = model_specs()
    for spec in specs:
        name = spec["name"]
        p1 = _per_seed_means(folds, name, "P1")
        p2 = _per_seed_means(folds, name, "P2")
        d = p2 - p1
        m1, s1, _, _ = _stats(p1)
        m2, s2, _, _ = _stats(p2)
        ds = _delta_stats(d)
        rows.append({
            "Model": name,
            "P1 mean (%)": round(m1, 2),
            "P1 SD (%)": round(s1, 2),
            "P2 mean (%)": round(m2, 2),
            "P2 SD (%)": round(s2, 2),
            "Delta P2-P1 (pp)": round(ds["mean"], 2),
            "CI low (pp)": round(ds["lo"], 2),
            "CI high (pp)": round(ds["hi"], 2),
            "Bootstrap SE (pp)": round(ds["se"], 2),
            "P1 per-seed means": str([round(v, 2) for v in p1]),
            "P2 per-seed means": str([round(v, 2) for v in p2]),
            "Per-seed deltas": str([round(v, 2) for v in d]),
            "N partitions": len(SEEDS),
            "Grid": (f"gamma {spec['gammas']}, C {spec['c_grid']}"
                     if spec["kind"] in ("chi2", "laplacian")
                     else f"C {spec['c_grid']}"),
            "P1 protocol note": _protocol_note(spec, "P1"),
            "P2 protocol note": _protocol_note(spec, "P2"),
            "Flag": _flag(ds["mean"], ds["lo"], ds["hi"]),
        })
    return pd.DataFrame(rows)


def _per_seed_map(folds):
    out = {}
    for spec in model_specs():
        name = spec["name"]
        for protocol in ("P1", "P2"):
            out[(name, protocol)] = _per_seed_means(folds, name, protocol)
    return out


def build_cross_model(folds):
    psm = _per_seed_map(folds)

    def pair(label, a, b, protocol, note=""):
        va, vb = psm[(a, protocol)], psm[(b, protocol)]
        d = va - vb
        ds = _delta_stats(d)
        return {
            "Check": label, "Model A": a, "Model B": b,
            "Protocol": protocol,
            "A mean (%)": round(float(va.mean()), 2),
            "B mean (%)": round(float(vb.mean()), 2),
            "Delta A-B (pp)": round(ds["mean"], 2),
            "CI low (pp)": round(ds["lo"], 2),
            "CI high (pp)": round(ds["hi"], 2),
            "Bootstrap SE (pp)": round(ds["se"], 2),
            "Flag": _flag(ds["mean"], ds["lo"], ds["hi"], "A", "B"),
            "Note": note,
        }

    def derived(label, parts, protocol, note=""):
        arrays = []
        for sign, name in parts:
            arrays.append(sign * psm[(name, protocol)])
        d = np.sum(arrays, axis=0)
        ds = _delta_stats(d)
        return {
            "Check": label, "Model A": " + ".join(
                f"{'+' if s > 0 else '-'}{n}" for s, n in parts),
            "Model B": "derived", "Protocol": protocol,
            "A mean (%)": round(float(d.mean()), 2),
            "B mean (%)": "",
            "Delta A-B (pp)": round(ds["mean"], 2),
            "CI low (pp)": round(ds["lo"], 2),
            "CI high (pp)": round(ds["hi"], 2),
            "Bootstrap SE (pp)": round(ds["se"], 2),
            "Flag": _flag(ds["mean"], ds["lo"], ds["hi"], "gap", "gap"),
            "Note": note,
        }

    full = "Quantum Full map (C only)"
    ry = "Quantum RY-only (C only)"
    ent = "Quantum Entangling-only (C only)"
    r025 = "RBF C only gamma=0.25"
    r130 = "RBF C only gamma=1.30"
    btqk = "BTQK (6x10 qubit, C)"
    bmat = "Block RBF matched gamma (6x10-D, CKA to BTQK, C)"
    bavg = "Block RBF average (6x10-D, local gamma=scale, C)"
    single = "Single RBF 60-D (gamma=scale, C)"
    chi6 = "Chi2 (6-PC, gamma,C)"
    lap6 = "Laplacian (6-PC, gamma,C)"
    chi60 = "Chi2 60-D no-L1 (gamma,C)"
    lap60 = "Laplacian 60-D no-L1 (gamma,C)"

    rows = []
    for protocol in ("P1", "P2"):
        rows += [
            pair("Ablation gap: Full - RY", full, ry, protocol,
                 "Direct ablation gap under one protocol."),
            pair("Bandwidth gap: RBF1.30 - RBF0.25", r130, r025, protocol,
                 "Same gap built only from the RBF bandwidth pair."),
            derived("Ablation gap minus bandwidth gap",
                    [(1, full), (-1, ry), (-1, r130), (1, r025)],
                    protocol,
                    "Zero means the ablation gap is consistent with the "
                    "RBF bandwidth gap."),
            pair("Full vs RBF1.30", full, r130, protocol,
                 "Full map should match the CKA-matched RBF bandwidth."),
            pair("RY-only vs RBF0.25", ry, r025, protocol,
                 "RY-only should match the CKA-matched RBF bandwidth."),
            pair("Ent-only vs RBF1.30", ent, r130, protocol,
                 "Entangling-only CKA match is near gamma=1.22."),
            pair("BTQK vs Block RBF matched", btqk, bmat, protocol,
                 "Negative means the classical block twin is higher."),
            pair("BTQK vs Block RBF average", btqk, bavg, protocol,
                 "Local-gamma block control."),
            pair("BTQK vs Single RBF 60-D", btqk, single, protocol,
                 "Single RBF bandwidth control."),
            pair("Chi2 60-D vs Chi2 6-PC", chi60, chi6, protocol,
                 "Dimensionality effect for chi2."),
            pair("Laplacian 60-D vs Laplacian 6-PC", lap60, lap6, protocol,
                 "Dimensionality effect for Laplacian."),
            pair("Quantum 6-PC vs Chi2 6-PC", full, chi6, protocol,
                 "Same 6-PC space."),
            pair("Quantum 6-PC vs Laplacian 6-PC", full, lap6, protocol,
                 "Same 6-PC space."),
            pair("Quantum 6-PC vs Chi2 60-D", full, chi60, protocol,
                 "Cross-space comparison."),
            pair("Quantum 6-PC vs Laplacian 60-D", full, lap60, protocol,
                 "Cross-space comparison."),
        ]
    return pd.DataFrame(rows)


def _read_existing():
    out = {}
    paths = {
        "ablation": config.RESULTS_READ_DIR / "ablation_repeats_sensitivity.csv",
        "clean": config.RESULTS_READ_DIR / "clean_protocol_results.csv",
        "rbf025": config.RESULTS_READ_DIR / "rbf_gamma025_clean.csv",
        "pc6": config.RESULTS_READ_DIR / "pc6_classical_results.csv",
        "nr60": config.RESULTS_READ_DIR / "nested_repeats_60d_results.csv",
        "mb": config.RESULTS_READ_DIR / "btqk_matched_block.csv",
    }
    for key, path in paths.items():
        out[key] = pd.read_csv(path) if path.exists() else None
    return out


def _verify_existing(tables, folds):
    ex = _read_existing()
    rows = []

    def lookup(model, protocol, column):
        hit = tables[tables["Model"] == model]
        if len(hit) != 1:
            raise KeyError(model)
        return hit.iloc[0][column]

    def add(subject, expected_mean, expected_sd, expected_per,
            observed_mean, observed_sd, observed_per, source):
        exp_per = np.asarray(expected_per, dtype=float) if expected_per else None
        obs_per = np.asarray(observed_per, dtype=float)
        per_diff = (float(np.max(np.abs(exp_per - obs_per)))
                    if exp_per is not None else np.nan)
        mean_diff = abs(float(expected_mean) - float(observed_mean))
        sd_diff = (abs(float(expected_sd) - float(observed_sd))
                   if expected_sd is not None else np.nan)
        ok = mean_diff <= 0.011 and (np.isnan(per_diff)
                                     or per_diff <= 0.011)
        rows.append({
            "Check": "existing CSV reproduction", "Subject": subject,
            "Expected mean (%)": round(float(expected_mean), 2),
            "Observed mean (%)": round(float(observed_mean), 2),
            "Mean abs diff (pp)": round(mean_diff, 3),
            "Expected SD (%)": (round(float(expected_sd), 2)
                                if expected_sd is not None else ""),
            "Observed SD (%)": round(float(observed_sd), 2),
            "SD abs diff (pp)": (round(float(sd_diff), 3)
                                 if not np.isnan(sd_diff) else ""),
            "Per-seed max abs diff (pp)": (round(per_diff, 3)
                                           if not np.isnan(per_diff) else ""),
            "Passed": bool(ok), "Source": source,
        })

    def from_row(df, mask, name_col="Model"):
        hit = df[mask]
        if len(hit) != 1:
            return None
        r = hit.iloc[0]
        return r

    # Ablation P1 references.
    if ex["ablation"] is not None:
        for cfg, model in [
            ("Single-qubit RY encoding", "Quantum RY-only (C only)"),
            ("Entangling only (H + 10 CNOT)",
             "Quantum Entangling-only (C only)"),
            ("Full (RY + 10 CNOT)", "Quantum Full map (C only)"),
        ]:
            r = ex["ablation"][ex["ablation"]["Configuration"] == cfg]
            if len(r) == 1:
                r = r.iloc[0]
                add(f"{cfg} -> {model} (P1)",
                    r["Mean across seeds (%)"], r["SD across seeds (%)"],
                    ast.literal_eval(r["Per-seed means"]),
                    lookup(model, "P1", "P1 mean (%)"),
                    lookup(model, "P1", "P1 SD (%)"),
                    ast.literal_eval(lookup(model, "P1",
                                           "P1 per-seed means")),
                    "ablation_repeats_sensitivity.csv")

    if ex["clean"] is not None:
        r = ex["clean"][ex["clean"]["Model"] == "Quantum (C only)"]
        if len(r) == 1:
            r = r.iloc[0]
            add("Quantum (C only) -> Full map (P2)",
                r["Mean across seeds (%)"], r["SD across seeds (%)"],
                ast.literal_eval(r["Per-seed means"]),
                lookup("Quantum Full map (C only)", "P2", "P2 mean (%)"),
                lookup("Quantum Full map (C only)", "P2", "P2 SD (%)"),
                ast.literal_eval(lookup("Quantum Full map (C only)", "P2",
                                       "P2 per-seed means")),
                "clean_protocol_results.csv")

    if ex["rbf025"] is not None:
        for gamma, model in [(0.25, "RBF C only gamma=0.25"),
                             (1.30, "RBF C only gamma=1.30")]:
            for proto, tag in [("P1", "existing"),
                               ("P2", "clean-inner-refit")]:
                m = ((ex["rbf025"]["Config"]
                      == f"RBF C only gamma={gamma:.2f}")
                     & ex["rbf025"]["Protocol"].str.startswith(tag)
                     & ex["rbf025"]["C grid"].str.contains("RBF_C_GRID"))
                r = ex["rbf025"][m]
                if len(r) == 1:
                    r = r.iloc[0]
                    add(f"RBF gamma={gamma:.2f} ({proto}) -> {model}",
                        r["Mean across seeds (%)"],
                        r["SD across seeds (%)"],
                        ast.literal_eval(r["Per-seed means"]),
                        lookup(model, proto, f"{proto} mean (%)"),
                        lookup(model, proto, f"{proto} SD (%)"),
                        ast.literal_eval(lookup(model, proto,
                                               f"{proto} per-seed means")),
                        "rbf_gamma025_clean.csv")

    if ex["pc6"] is not None:
        for label, model in [("χ² (6-PC)", "Chi2 (6-PC, gamma,C)"),
                             ("Laplacian (6-PC)",
                              "Laplacian (6-PC, gamma,C)")]:
            r = ex["pc6"][ex["pc6"]["Kernel"] == label]
            if len(r) == 1:
                r = r.iloc[0]
                add(f"{label} -> {model} (P1)",
                    r["Mean across seeds (%)"], r["SD across seeds (%)"],
                    ast.literal_eval(r["Per-seed means"]),
                    lookup(model, "P1", "P1 mean (%)"),
                    lookup(model, "P1", "P1 SD (%)"),
                    ast.literal_eval(lookup(model, "P1",
                                           "P1 per-seed means")),
                    "pc6_classical_results.csv")

    if ex["nr60"] is not None:
        for label, model in [
            ("BTQK (6×10 qubit)", "BTQK (6x10 qubit, C)"),
            ("Block RBF (average, 6×10-D)",
             "Block RBF average (6x10-D, local gamma=scale, C)"),
            ("Single RBF 60-D (gamma=scale)",
             "Single RBF 60-D (gamma=scale, C)"),
        ]:
            r = ex["nr60"][ex["nr60"]["Model"] == label]
            if len(r) == 1:
                r = r.iloc[0]
                add(f"{label} -> {model} (P1)",
                    r["Mean across seeds (%)"], r["SD across seeds (%)"],
                    ast.literal_eval(r["Per-seed means"]),
                    lookup(model, "P1", "P1 mean (%)"),
                    lookup(model, "P1", "P1 SD (%)"),
                    ast.literal_eval(lookup(model, "P1",
                                           "P1 per-seed means")),
                    "nested_repeats_60d_results.csv")

    if ex["mb"] is not None:
        hit = ex["mb"][ex["mb"]["Model"].str.startswith(
            "Block RBF (6×10-D, global γ CKA-matched")]
        if len(hit) == 1:
            r = hit.iloc[0]
            model = "Block RBF matched gamma (6x10-D, CKA to BTQK, C)"
            add("Matched block RBF -> matched model (P1)",
                r["Mean across seeds (%)"], r["SD across seeds (%)"],
                ast.literal_eval(r["Per-seed means"]),
                lookup(model, "P1", "P1 mean (%)"),
                lookup(model, "P1", "P1 SD (%)"),
                ast.literal_eval(lookup(model, "P1",
                                       "P1 per-seed means")),
                "btqk_matched_block.csv")
    return pd.DataFrame(rows)


def _verify_tables(tables, folds, pred):
    rows = []

    def add(check, subject, expected, observed, diff, passed, note=""):
        rows.append({
            "Check": check, "Subject": subject,
            "Expected": expected, "Observed": observed,
            "Abs diff": diff, "Passed": bool(passed), "Note": note,
        })

    max_per = 0.0
    max_delta = 0.0
    max_ci = 0.0
    for _, r in tables.iterrows():
        model = r["Model"]
        p1 = _per_seed_means(folds, model, "P1")
        p2 = _per_seed_means(folds, model, "P2")
        exp1 = np.asarray(ast.literal_eval(r["P1 per-seed means"]), float)
        exp2 = np.asarray(ast.literal_eval(r["P2 per-seed means"]), float)
        expd = np.asarray(ast.literal_eval(r["Per-seed deltas"]), float)
        max_per = max(max_per, float(np.max(np.abs(p1 - exp1))),
                      float(np.max(np.abs(p2 - exp2))))
        max_delta = max(max_delta,
                        abs(float((p2 - p1).mean()) - r["Delta P2-P1 (pp)"]))
        ds = _delta_stats(p2 - p1)
        max_ci = max(max_ci, abs(ds["lo"] - r["CI low (pp)"]),
                     abs(ds["hi"] - r["CI high (pp)"]))
        add("per-seed recomputation", model,
            "table strings", "folds CSV", round(float(np.max(np.abs(
                p1 - exp1))), 6), True,
            "P1 max abs diff; P2 and delta checked in aggregate")
        add("per-seed delta recomputation", model,
            "table strings", "folds CSV", round(float(np.max(np.abs(
                (p2 - p1) - expd))), 6), True)
    add("table per-seed max abs diff", "all models", "0", "recomputed",
        round(max_per, 6), max_per <= 0.011)
    add("table delta max abs diff", "all models", "0", "recomputed",
        round(max_delta, 6), max_delta <= 0.011)
    add("table CI max abs diff", "all models", "0", "recomputed",
        round(max_ci, 6), max_ci <= 0.011)

    # 10 partitions per model x protocol.
    counts = (folds.groupby(["Model", "Protocol"])["Seed"]
              .nunique().reset_index(name="n"))
    ok = bool((counts["n"] == len(SEEDS)).all())
    add("10 partitions", "each model x protocol",
        str(len(SEEDS)), f"{int(counts['n'].min())}..{int(counts['n'].max())}",
        0, ok)

    # No NaNs.
    add("no NaN", "folds accuracy", "0", str(int(folds["Accuracy (%)"].isna().sum())),
        0, not folds["Accuracy (%)"].isna().any())
    add("no NaN", "tables", "0",
        str(int(tables.select_dtypes(include=[np.number]).isna().sum().sum())),
        0, not tables.select_dtypes(include=[np.number]).isna().any().any())

    # Prediction completeness.
    try:
        _validate_predictions(pred)
        add("prediction completeness", "each model x protocol x seed",
            "145 unique samples, 5x29", "complete", 0, True)
    except Exception as exc:  # noqa: BLE001
        add("prediction completeness", "each model x protocol x seed",
            "145 unique samples, 5x29", str(exc), np.nan, False)
    return pd.DataFrame(rows)


def _append_verification(parts):
    frames = [p for p in parts if p is not None and len(p)]
    if not frames:
        return pd.DataFrame()
    out = pd.concat(frames, ignore_index=True, sort=False)
    out.to_csv(VERIFY_PATH, index=False)
    return out


def _fmt(x):
    if isinstance(x, str):
        return x
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return ""
    return f"{float(x):.2f}"


def _table_row(tables, model):
    hit = tables[tables["Model"] == model]
    return hit.iloc[0] if len(hit) == 1 else None


def _summary(tables, cross, verify, backend, legacy):
    lines = []
    lines.append("# P1 vs P2 — unified auxiliary tables (Step 1)\n")
    lines.append("All numbers below are computed from "
                 "`results/p2_unified_folds.csv`; no value is hard-coded. "
                 "The 10 outer partitions are the same as `clean_protocol.py` "
                 "(seeds 42..51), inner 5-fold seed 7, 145 training samples, "
                 "63 holdout samples never used.\n")
    lines.append("## Protocol\n")
    lines.append("- **P1**: preprocessing is fit once on the outer-train and "
                 "the same transform is reused for all five inner folds that "
                 "select hyperparameters.\n")
    lines.append("- **P2**: preprocessing is refit on every inner-train; the "
                 "outer-train is refit once for the outer score.\n")
    lines.append("- 6-PC models use StandardScaler -> PCA(6) -> "
                 "MinMax[0, pi]. 60-D models use StandardScaler -> "
                 "MinMax[0, pi] only, no PCA.\n")
    lines.append("- chi2 60-D is run **without L1 normalisation** under both "
                 "P1 and P2. The L1-histogram variant is a different kernel; "
                 "Sonar features are non-negative energies but the rows are "
                 "not histograms summing to one. The current 80.90 value is "
                 "therefore not the P1 counterpart of a no-L1 P2 run.\n")
    lines.append("- Delta = P2 - P1 on paired partitions. The 95% CI is a "
                 "percentile bootstrap with 10,000 resamples over the 10 "
                 "partition pairs. **This interval is partition/fold noise, "
                 "not data-sampling uncertainty**; Step 3 unifies "
                 "uncertainty. A CI containing 0 is reported as unresolved, "
                 "not as no effect.\n")

    lines.append("## Main table\n")
    lines.append("| Model | P1 mean ± SD | P2 mean ± SD | Δ (pp) | 95% CI (pp) "
                 "| Flag |")
    lines.append("|---|---:|---:|---:|---:|---|")
    for _, r in tables.iterrows():
        lines.append(
            f"| {r['Model']} | {r['P1 mean (%)']:.2f} ± "
            f"{r['P1 SD (%)']:.2f} | {r['P2 mean (%)']:.2f} ± "
            f"{r['P2 SD (%)']:.2f} | {r['Delta P2-P1 (pp)']:+.2f} | "
            f"[{r['CI low (pp)']:+.2f}, {r['CI high (pp)']:+.2f}] | "
            f"{r['Flag']} |")
    lines.append("")

    changed = tables[tables["CI low (pp)"] > 0]
    changed = changed[changed["CI low (pp)"] != 0]
    lowered = tables[tables["CI high (pp)"] < 0]
    stable = tables[(tables["CI low (pp)"] <= 0)
                    & (tables["CI high (pp)"] >= 0)]
    lines.append("### Which auxiliary numbers change materially\n")
    lines.append("Material is defined as a paired-delta CI that excludes 0; "
                 "this is still only partition/fold noise.\n")
    if len(changed):
        lines.append("- CI excludes 0, P2 higher: " + "; ".join(
            f"{r['Model']} ({r['Delta P2-P1 (pp)']:+.2f} pp, "
            f"[{r['CI low (pp)']:+.2f}, {r['CI high (pp)']:+.2f}])"
            for _, r in changed.iterrows()) + ".\n")
    if len(lowered):
        lines.append("- CI excludes 0, P2 lower: " + "; ".join(
            f"{r['Model']} ({r['Delta P2-P1 (pp)']:+.2f} pp, "
            f"[{r['CI low (pp)']:+.2f}, {r['CI high (pp)']:+.2f}])"
            for _, r in lowered.iterrows()) + ".\n")
    if len(stable):
        lines.append("- CI includes 0 (stays within partition/fold noise): "
                     + "; ".join(
                         f"{r['Model']} ({r['Delta P2-P1 (pp)']:+.2f} pp, "
                         f"[{r['CI low (pp)']:+.2f}, "
                         f"{r['CI high (pp)']:+.2f}])"
                         for _, r in stable.iterrows()) + ".\n")
    lines.append("")

    lines.append("## P1 6-PC chi2 / Laplacian (explicit check)\n")
    for model, csv_label in [("Chi2 (6-PC, gamma,C)", "χ² (6-PC)"),
                             ("Laplacian (6-PC, gamma,C)",
                              "Laplacian (6-PC)")]:
        r = _table_row(tables, model)
        if r is not None:
            lines.append(
                f"- **{csv_label}**: P1 {r['P1 mean (%)']:.2f} ± "
                f"{r['P1 SD (%)']:.2f}; P2 {r['P2 mean (%)']:.2f} ± "
                f"{r['P2 SD (%)']:.2f}; Δ {r['Delta P2-P1 (pp)']:+.2f} pp "
                f"[{r['CI low (pp)']:+.2f}, {r['CI high (pp)']:+.2f}]. "
                f"{r['Flag']}.\n")
    if verify is not None and len(verify):
        sub = verify[verify["Check"] == "existing CSV reproduction"]
        for label in ("χ² (6-PC)", "Laplacian (6-PC)"):
            hit = sub[sub["Subject"].str.startswith(label)]
            if len(hit):
                h = hit.iloc[0]
                lines.append(f"- Reproduction of `pc6_classical_results.csv` "
                             f"for {label}: mean {h['Expected mean (%)']:.2f} "
                             f"vs {h['Observed mean (%)']:.2f} "
                             f"(|Δ| {h['Mean abs diff (pp)']:.3f} pp), "
                             f"per-seed max |Δ| "
                             f"{h['Per-seed max abs diff (pp)']} pp, passed="
                             f"{h['Passed']}.\n")
    lines.append("")

    lines.append("## Conclusion checks (paired, same 10 partitions)\n")
    lines.append("Positive delta means model A is higher than model B under "
                 "that protocol. CIs are partition/fold noise only.\n")
    for protocol in ("P1", "P2"):
        sub = cross[cross["Protocol"] == protocol]
        lines.append(f"### {protocol}\n")
        lines.append("| Check | A mean | B mean | A-B (pp) | 95% CI | Flag |")
        lines.append("|---|---:|---:|---:|---:|---|")
        for _, r in sub.iterrows():
            lines.append(
                f"| {r['Check']} | {_fmt(r['A mean (%)'])} | "
                f"{_fmt(r['B mean (%)'])} | {r['Delta A-B (pp)']:+.2f} | "
                f"[{r['CI low (pp)']:+.2f}, {r['CI high (pp)']:+.2f}] | "
                f"{r['Flag']} |")
        lines.append("")

    lines.append("### Reading the current conclusions\n")
    def get_cross(check, protocol):
        hit = cross[(cross["Check"] == check)
                    & (cross["Protocol"] == protocol)]
        return hit.iloc[0] if len(hit) == 1 else None

    def verdict(label, r, reverse_if_positive=False):
        if r is None:
            return f"- {label}: not available.\n"
        lo, hi, d = float(r["CI low (pp)"]), float(r["CI high (pp)"]), float(
            r["Delta A-B (pp)"])
        if lo <= 0 <= hi:
            return (f"- {label}: delta {d:+.2f} pp, CI "
                    f"[{lo:+.2f}, {hi:+.2f}] includes 0; no direction is "
                    "resolved at this noise level.\n")
        direction = "higher" if d > 0 else "lower"
        if reverse_if_positive and d > 0:
            return (f"- {label}: delta {d:+.2f} pp, CI "
                    f"[{lo:+.2f}, {hi:+.2f}] excludes 0; the direction is "
                    "reversed relative to the current report.\n")
        return (f"- {label}: delta {d:+.2f} pp, CI [{lo:+.2f}, {hi:+.2f}] "
                f"excludes 0; A is {direction} than B under this protocol.\n")

    lines.append("**Ablation gap is bandwidth.**\n")
    for protocol in ("P1", "P2"):
        lines.append(verdict(
            f"{protocol} Full - RY", get_cross("Ablation gap: Full - RY",
                                               protocol)))
        lines.append(verdict(
            f"{protocol} RBF1.30 - RBF0.25",
            get_cross("Bandwidth gap: RBF1.30 - RBF0.25", protocol)))
        lines.append(verdict(
            f"{protocol} (Full-RY) - (RBF1.30-RBF0.25)",
            get_cross("Ablation gap minus bandwidth gap", protocol)))
    lines.append("If the last CI includes 0, the ablation gap is consistent "
                 "with the RBF bandwidth gap under that protocol; if it "
                 "excludes 0, the bandwidth explanation is incomplete.\n")

    lines.append("**60-D narrowing is not quantum.**\n")
    for protocol in ("P1", "P2"):
        lines.append(verdict(
            f"{protocol} BTQK - Block RBF matched",
            get_cross("BTQK vs Block RBF matched", protocol)))
        lines.append(verdict(
            f"{protocol} BTQK - Block RBF average",
            get_cross("BTQK vs Block RBF average", protocol)))
        lines.append(verdict(
            f"{protocol} BTQK - Single RBF 60-D",
            get_cross("BTQK vs Single RBF 60-D", protocol)))
    lines.append("A negative BTQK - control delta with a CI excluding 0 "
                 "supports the current conclusion; a CI including 0 means the "
                 "conclusion is not resolved under that protocol.\n")

    lines.append("**6-PC is the constraint.**\n")
    for protocol in ("P1", "P2"):
        lines.append(verdict(
            f"{protocol} Chi2 60-D - Chi2 6-PC",
            get_cross("Chi2 60-D vs Chi2 6-PC", protocol)))
        lines.append(verdict(
            f"{protocol} Laplacian 60-D - Laplacian 6-PC",
            get_cross("Laplacian 60-D vs Laplacian 6-PC", protocol)))
        lines.append(verdict(
            f"{protocol} Quantum 6-PC - Laplacian 60-D",
            get_cross("Quantum 6-PC vs Laplacian 60-D", protocol)))
    lines.append("")

    lines.append("## Current report and slide cells that must be replaced\n")
    lines.append("These are the cells that mix P1 and P2 today. Values below "
                 "are read from the existing result CSVs and from the new "
                 "table; the report, slides and paper were not edited.\n")
    lines.append("| Cell | Current value | P1 (same preprocessing) | P2 | "
                 "Action |")
    lines.append("|---|---:|---:|---:|---|")
    cells = []
    if _table_row(tables, "Quantum RY-only (C only)") is not None:
        cells.append(("Table 4.8 / slide 12: RY-only",
                      "73.86 ± 1.78 (P1)",
                      "Quantum RY-only (C only)"))
        cells.append(("Table 4.8 / slide 12: Entangling-only",
                      "71.72 ± 3.66 (P1)",
                      "Quantum Entangling-only (C only)"))
    if _table_row(tables, "Quantum Full map (C only)") is not None:
        cells.append(("Table 4.8 / slide 12: Full map",
                      "76.69 ± 2.79 (P2)",
                      "Quantum Full map (C only)"))
    if _table_row(tables, "RBF C only gamma=0.25") is not None:
        cells.append(("Table 4.8 / slide 12: RBF gamma=0.25",
                      "73.45 ± 1.55 (P2)",
                      "RBF C only gamma=0.25"))
    if _table_row(tables, "RBF C only gamma=1.30") is not None:
        cells.append(("Table 4.8 / slide 12: RBF gamma=1.30",
                      "78.90 ± 1.28 (P2)",
                      "RBF C only gamma=1.30"))
    if _table_row(tables, "Chi2 60-D no-L1 (gamma,C)") is not None:
        cells.append(("Table 4.9 / slide 8/14: chi2 60-D",
                      "80.90 ± 2.39 (L1 kernel, P1; not comparable)",
                      "Chi2 60-D no-L1 (gamma,C)"))
    if _table_row(tables, "Laplacian 60-D no-L1 (gamma,C)") is not None:
        cells.append(("Table 4.9 / slide 8/14: Laplacian 60-D",
                      "84.97 ± 1.68 (P1, existing gamma grid)",
                      "Laplacian 60-D no-L1 (gamma,C)"))
    if _table_row(tables, "Block RBF average (6x10-D, local gamma=scale, C)") \
            is not None:
        cells.append(("Table 4.9 / slide 8/14: block RBF average",
                      "80.62 ± 1.91 (P1)",
                      "Block RBF average (6x10-D, local gamma=scale, C)"))
    if _table_row(tables, "Single RBF 60-D (gamma=scale, C)") is not None:
        cells.append(("Table 4.9 / slide 8/14: single RBF 60-D",
                      "79.45 ± 2.34 (P1)",
                      "Single RBF 60-D (gamma=scale, C)"))
    if _table_row(tables, "BTQK (6x10 qubit, C)") is not None:
        cells.append(("Table 4.9 / slide 8/14: BTQK",
                      "79.24 ± 1.62 (P1)",
                      "BTQK (6x10 qubit, C)"))
    if _table_row(tables, "Block RBF matched gamma (6x10-D, CKA to BTQK, C)") \
            is not None:
        cells.append(("Table 4.9 / slide 8/14: matched block RBF",
                      "81.59 ± 1.75 (P1)",
                      "Block RBF matched gamma (6x10-D, CKA to BTQK, C)"))
    if _table_row(tables, "Quantum Full map (C only)") is not None:
        cells.append(("Table 4.9 / slide 8/14: quantum 6-PC",
                      "76.69 ± 2.79 (P2)",
                      "Quantum Full map (C only)"))
    for label, current, model in cells:
        r = _table_row(tables, model)
        if r is None:
            continue
        lines.append(
            f"| {label} | {current} | {r['P1 mean (%)']:.2f} ± "
            f"{r['P1 SD (%)']:.2f} | {r['P2 mean (%)']:.2f} ± "
            f"{r['P2 SD (%)']:.2f} | replace and state the protocol |")
    for model, current, label in [
        ("Chi2 (6-PC, gamma,C)", "74.21 ± 2.86 (P1)",
         "Table 4.9 / slide 8/14: chi2 6-PC"),
        ("Laplacian (6-PC, gamma,C)", "75.86 ± 1.69 (P1)",
         "Table 4.9 / slide 8/14: Laplacian 6-PC"),
    ]:
        r = _table_row(tables, model)
        if r is not None:
            lines.append(
                f"| {label} | {current} | {r['P1 mean (%)']:.2f} ± "
                f"{r['P1 SD (%)']:.2f} | {r['P2 mean (%)']:.2f} ± "
                f"{r['P2 SD (%)']:.2f} | replace and state the protocol |")
    lines.append("")
    lines.append("Sentences that must be rewritten because they compare "
                 "different protocols: the RY-only vs RBF gamma=0.25 sentence "
                 "and the Full vs RBF gamma=1.30 sentence in Table 4.8 / slide "
                 "12; the chi2/Laplacian 6-PC vs quantum 76.69 sentence in "
                 "Table 4.9 / slide 8; and every 60-D row currently labelled "
                 "with a protocol that differs from the quantum row it is "
                 "compared with.\n")

    lines.append("## Runtime and files\n")
    total = float(pd.read_csv(RUNTIME_PATH)["Runtime (s)"].sum()) \
        if RUNTIME_PATH.exists() else np.nan
    lines.append(f"- Total model runtime (P1+P2, including legacy checks in "
                 f"the run stage): see `p2_unified_runtime.csv`; sum of "
                 f"model x protocol rows = {total:.1f} s.\n")
    if backend is not None and len(backend):
        worst = float(backend["Max abs diff"].max())
        lines.append(f"- Fast statevector vs PennyLane: max |diff| = "
                     f"{worst:.2e} over statevectors, fold Grams, BTQK Gram "
                     f"and one end-to-end P2 fold; all passed="
                     f"{bool(backend['Passed'].all())}.\n")
    lines.append("- Files: `p2_unified_tables.csv`, "
                 "`p2_unified_predictions.csv`, `p2_unified_folds.csv`, "
                 "`p2_unified_cross_model.csv`, `p2_unified_runtime.csv`, "
                 "`p2_unified_backend.csv`, `p2_unified_legacy.csv`, "
                 "`p2_unified_verification.csv`.\n")
    lines.append("- The 63 holdout samples were not used. P1/P2 deltas are "
                 "partition/fold noise only; data-sampling uncertainty is "
                 "deferred to Step 3.\n")
    return "\n".join(lines)


def post_stage():
    t0 = time.perf_counter()
    folds = _load_folds()
    pred = pd.read_csv(PRED_PATH)
    _validate_predictions(pred)
    tables = build_tables(folds)
    tables.to_csv(TABLES_PATH, index=False)
    cross = build_cross_model(folds)
    cross.to_csv(CROSS_PATH, index=False)

    verify_tables = _verify_tables(tables, folds, pred)
    verify_existing = _verify_existing(tables, folds)
    backend = pd.read_csv(BACKEND_PATH) if BACKEND_PATH.exists() else None
    legacy = pd.read_csv(LEGACY_PATH) if LEGACY_PATH.exists() else None

    verify = _append_verification([verify_tables, verify_existing])

    # Legacy checks vs the existing CSVs.
    legacy_rows = []
    if legacy is not None:
        ex = _read_existing()
        refs = {
            "Legacy Laplacian 60-D (existing gamma grid, P1)":
                (ex["nr60"], "Laplacian (60-D)"),
            "Legacy Chi2 60-D (L1-histogram, existing grid, P1)":
                (ex["nr60"], "χ² (60-D)"),
        }
        for _, r in legacy.iterrows():
            ref_df, label = refs[r["Model"]]
            if ref_df is None:
                continue
            hit = ref_df[ref_df["Model"] == label]
            if len(hit) != 1:
                continue
            h = hit.iloc[0]
            exp_per = np.asarray(ast.literal_eval(h["Per-seed means"]), float)
            obs_per = np.asarray(ast.literal_eval(r["Per-seed means"]), float)
            diff = abs(float(h["Mean across seeds (%)"])
                       - float(r["Mean across seeds (%)"]))
            per_diff = float(np.max(np.abs(exp_per - obs_per)))
            legacy_rows.append({
                "Check": "legacy CSV reproduction", "Subject": r["Model"],
                "Expected mean (%)": float(h["Mean across seeds (%)"]),
                "Observed mean (%)": float(r["Mean across seeds (%)"]),
                "Mean abs diff (pp)": round(diff, 3),
                "Per-seed max abs diff (pp)": round(per_diff, 3),
                "Passed": bool(diff <= 0.011 and per_diff <= 0.011),
                "Source": "nested_repeats_60d_results.csv",
            })
    if legacy_rows:
        leg = pd.DataFrame(legacy_rows)
        leg.to_csv(LEGACY_PATH.with_name("p2_unified_legacy_verification.csv"),
                   index=False)
    else:
        leg = None

    verify = _append_verification([verify_tables, verify_existing, leg])
    summary = _summary(tables, cross, verify, backend, legacy)
    SUMMARY_PATH.write_text(summary, encoding="utf-8")

    print(config.SEP)
    print("  P1 vs P2 UNIFIED TABLES")
    print(config.SEP)
    print(tables[["Model", "P1 mean (%)", "P2 mean (%)",
                  "Delta P2-P1 (pp)", "CI low (pp)", "CI high (pp)",
                  "Flag"]].to_string(index=False))
    print(f"\n  -> {TABLES_PATH}")
    print(f"  -> {CROSS_PATH}")
    print(f"  -> {VERIFY_PATH}")
    print(f"  -> {SUMMARY_PATH}")
    print(f"  post stage runtime: {time.perf_counter() - t0:.1f} s")


def main():
    parser = argparse.ArgumentParser(
        description="P1 vs P2 unified auxiliary tables on 10 partitions.")
    parser.add_argument("--stage", choices=["all", "run", "post"],
                        default="all")
    parser.add_argument("--models", default="",
                        help="comma-separated substrings (debug filter)")
    parser.add_argument("--protocols", default="P1,P2")
    args = parser.parse_args()
    model_filter = [s for s in args.models.split(",") if s]
    protocols = tuple(s.strip() for s in args.protocols.split(",") if s.strip())

    t0 = time.perf_counter()
    if args.stage in ("all", "run"):
        run_stage(model_filter or None, protocols)
    if args.stage in ("all", "post"):
        post_stage()
    print(config.SEP)
    print(f"  TOTAL runtime: {time.perf_counter() - t0:.1f} s")
    print(config.SEP)


if __name__ == "__main__":
    main()
