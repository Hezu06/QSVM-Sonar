"""P1 vs P2 for the 60-D and BTQK/block models on the clean_protocol partitions.

Scope
-----
Six models, each run under P1 and P2 on exactly the ten partitions of
``clean_protocol.py`` (outer seeds 42..51, stratified 5-fold; inner stratified
5-fold, seed 7; 145 training samples; the 63 holdout samples are never used):

1. chi2 60-D, no PCA, **no L1 normalisation**, tune (gamma, C);
2. Laplacian 60-D, no PCA, tune (gamma, C);
3. single RBF 60-D, gamma = 1/(60*var(fit set)), tune C;
4. block RBF average of six 10-D RBF, gamma_b = 1/(10*var(block)), tune C;
5. block RBF with one global gamma CKA-matched to the BTQK Gram, tune C;
6. BTQK, six 10-qubit fidelity kernels averaged, tune C.

Protocols
---------
P1
    Preprocessing is fit once on the outer-train and the same transform is
    reused for all five inner folds that select hyperparameters; the outer
    score also uses that transform.  Data-dependent bandwidths (gamma='scale',
    the per-block gammas, and the CKA-matched gamma) are computed once on that
    outer-train and reused inside the inner folds.  Note one correction to the
    existing block-average artifact: ``nested_repeats_60d._nested_block`` calls
    ``_block_rbf(B, A)`` for the outer cross-kernel, and ``_block_rbf`` derives
    its per-block gammas from its first argument, so the existing 80.62 ± 1.91
    uses gammas computed on the outer-validation features.  That is a
    validation-feature leak.  This module derives every block gamma from the
    fit set (outer-train for P1, inner-train for each P2 inner split,
    outer-train for the outer score).  The block-average P1 mean still matches
    at 80.62, but its per-seed spread is 2.44 rather than 1.91.
P2
    Every inner split fits StandardScaler -> MinMax[0, pi] on its own
    inner-train, transforms inner-train and inner-validation with it, and
    selects the configuration on inner-validation.  Data-dependent bandwidths
    are recomputed from the inner-train of that split (including the CKA
    match, which uses only unlabeled inner-train Gram matrices).  The
    outer-train is then refit once more, the selected configuration is
    trained, and the outer-validation fold is scored.  This is the protocol of
    ``clean_protocol.py``.

Both protocols use the same preprocessing variant for every row: per-row L1
normalisation is **not** used anywhere.  Sonar features are non-negative
band energies, but rows do not sum to one, so the L1-histogram variant is a
different kernel.  The existing 80.90 chi2 60-D value was produced with L1
rows (``nested_repeats_60d.py`` -> ``full_dim._prepare(..., hist=True)``) and
is therefore not the P1 counterpart of a no-L1 P2 run.  It is checked here as
a legacy diagnostic but is not reused in the table.

Gamma grids for chi2 60-D
-------------------------
``full_dim.KERNELS["chi2"]`` uses gamma {5, 10, 20, 50, 100}, a grid calibrated
for L1-normalised rows.  Under StandardScaler -> MinMax[0, pi] the median
pairwise chi2 distance of the 145 training samples is 20.14, so gamma = 5
already gives a median kernel value exp(-5*20.14) = 1.8e-44 and the whole grid
collapses the kernel to the identity.  A literal application of that grid
therefore measures nothing (about 53% accuracy, identical under P1 and P2).
The gamma grid is rescaled to the no-L1 distance scale
{0.005, 0.01, 0.02, 0.04, 0.08, 0.15}, mapping the median pair from kernel
0.90 to 0.049; the C grid {1, 2, 5, 10} is unchanged from ``full_dim``.  The
literal-grid result is reported as a diagnostic, not as the model row.

Statistics
----------
Delta = P2 - P1 paired by partition (one mean per seed).  The 95% interval is
a percentile bootstrap with 10,000 paired resamples over the ten partition
pairs.  It describes partition/fold-split noise only; it is not a
data-sampling interval for the 145 training samples.

Outputs
-------
results/p2_60d_btqk.csv              one row per model: P1/P2 mean and SD,
                                     paired delta, bootstrap CI, per-seed and
                                     per-fold values, P2 picks, notes.
results/p2_60d_btqk_predictions.csv  per sample out-of-fold predictions for
                                     every model x protocol x seed x fold.

Run:  python -m sonar_qsvm.p2_60d_btqk
"""

import time

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score
from sklearn.metrics.pairwise import rbf_kernel
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from sklearn.svm import SVC

from . import config, data
from .diagnostics import cka
from .full_dim import KERNELS, chi2_kernel, laplacian_kernel
from .preprocessing import gamma_scale_of
from .quantum_kernel import block_kernel

SEEDS = list(range(config.RANDOM_STATE, config.RANDOM_STATE + 10))
N_BOOT = 10_000
BOOTSTRAP_SEED = 20261217

RESULTS_PATH = config.RESULTS_DIR / "p2_60d_btqk.csv"
PREDICTIONS_PATH = config.RESULTS_DIR / "p2_60d_btqk_predictions.csv"

# Grids.  The C grid of the two histogram kernels is taken verbatim from
# full_dim.KERNELS; the Laplacian gamma grid is the full_dim grid (it was
# calibrated on the same StandardScaler -> MinMax space used here).  The chi2
# gamma grid is rescaled for no-L1 rows (see module docstring).
_C_CHI = list(KERNELS["chi2"][2])                 # [1, 2, 5, 10]
_C_LAP = list(KERNELS["laplacian"][2])            # [1, 2, 5, 10]
_G_LAP = list(KERNELS["laplacian"][1])            # [0.02, 0.05, 0.1, 0.2, 0.5]
_G_CHI_L1 = list(KERNELS["chi2"][1])              # legacy L1 grid, diagnostic
_G_CHI_NO_L1 = [0.005, 0.01, 0.02, 0.04, 0.08, 0.15]
C_60 = [1.0, 2.0]                                 # BTQK / block / single rows

# Same pre-declared CKA matching rule as btqk_matched_block.py.
COARSE_GAMMA = np.geomspace(0.005, 2.0, 80)
REFINE_FACTOR = 1.2
N_REFINE = 21

PREP_NOTE = ("StandardScaler -> MinMax[0, pi], no PCA, no L1; fit on the "
             "inner-train for every P2 inner split and on the outer-train "
             "for P1 inner folds and for every outer score.")

_BOOT_RNG = np.random.default_rng(BOOTSTRAP_SEED)
BOOT_IDX = _BOOT_RNG.integers(0, len(SEEDS), size=(N_BOOT, len(SEEDS)))


# ---------------------------------------------------------------- preprocessing
class Prep60:
    """StandardScaler -> MinMax([0, pi]); no PCA, no L1 normalisation."""

    def fit(self, X):
        self.scaler = StandardScaler().fit(X)
        self.angle = MinMaxScaler((0, np.pi)).fit(
            self.scaler.transform(X))
        return self

    def transform(self, X):
        return self.angle.transform(self.scaler.transform(X))


class L1Prep:
    """Row-wise L1 normalisation, used only for the legacy chi2 check."""

    def fit(self, X):
        return self

    def transform(self, X):
        X = np.asarray(X, dtype=float)
        return X / np.maximum(X.sum(axis=1, keepdims=True), 1e-12)


# --------------------------------------------------------------- statevectors
# The BTQK circuit is RY encoding plus nine adjacent CNOT-RZ-CNOT blocks on
# ten qubits.  Its statevector has a closed form; this is the same speed-up
# used by clean_protocol.py for the six-qubit map, validated against the
# existing PennyLane construction (quantum_kernel.block_kernel) below.
_PAIRS10 = [(i, i + 1) for i in range(config.QUBITS_PER_BLOCK - 1)]


def _bits(d):
    return ((np.arange(1 << d)[:, None] >> np.arange(d - 1, -1, -1)) & 1)


_BITS10 = _bits(config.QUBITS_PER_BLOCK)
_SGN10 = (2 * _BITS10 - 1).astype(float)


def _state_full(X, pairs):
    """Closed form of RY + adjacent CNOT-RZ-CNOT blocks (one repetition)."""
    X = np.asarray(X, dtype=float)
    n, d = X.shape
    if d != config.QUBITS_PER_BLOCK:
        raise ValueError(f"expected {config.QUBITS_PER_BLOCK} angles, got {d}")
    dim = 1 << d
    amp = np.ones((n, dim))
    for i in range(d):
        amp *= np.where(_BITS10[:, i][None, :] == 1,
                        np.sin(X[:, i] / 2)[:, None],
                        np.cos(X[:, i] / 2)[:, None])
    phase = np.zeros((n, dim))
    for i, j in pairs:
        phase += (-0.5 * (X[:, i] * X[:, j])[:, None]
                  * _SGN10[:, i][None, :] * _SGN10[:, j][None, :])
    return amp * np.exp(1j * phase)


def _sl(b):
    return slice(b * config.QUBITS_PER_BLOCK,
                 (b + 1) * config.QUBITS_PER_BLOCK)


def _btqk_blocks(A):
    A = np.asarray(A, dtype=float)
    if A.ndim != 2 or A.shape[1] != config.N_BLOCKS * config.QUBITS_PER_BLOCK:
        raise ValueError(f"BTQK expects 60 columns, got {A.shape}")
    return [_state_full(A[:, _sl(b)], _PAIRS10)
            for b in range(config.N_BLOCKS)]


def _btqk_self(blocks):
    return np.mean([np.abs(S @ S.conj().T) ** 2 for S in blocks], axis=0)


def _btqk_cross(train_blocks, B):
    ks = []
    for b, S in enumerate(train_blocks):
        S_b = _state_full(B[:, _sl(b)], _PAIRS10)
        ks.append(np.abs(S_b @ S.conj().T) ** 2)
    return np.mean(ks, axis=0)


# ------------------------------------------------------------------- kernels
def _block_rbf(A, B, gamma=None, gammas=None):
    """Mean of six 10-D RBF kernels; rows of A x rows of B."""
    ks = []
    for b in range(config.N_BLOCKS):
        g = gammas[b] if gammas is not None else gamma
        ks.append(rbf_kernel(A[:, _sl(b)], B[:, _sl(b)], gamma=float(g)))
    return np.mean(ks, axis=0)


def _local_block_gammas(A):
    return [1.0 / (config.QUBITS_PER_BLOCK * A[:, _sl(b)].var())
            for b in range(config.N_BLOCKS)]


def _match_gamma(A, K_bt):
    """Coarse+refine gamma search maximising CKA(block RBF, BTQK).

    Identical to btqk_matched_block.py: 80-point coarse geometric grid from
    0.005 to 2.0, then 21 points in +/-20% around the coarse maximum.  Only
    Gram matrices are used; labels never enter the match.
    """
    coarse = [(float(g), cka(_block_rbf(A, A, gamma=g), K_bt))
              for g in COARSE_GAMMA]
    g0 = max(coarse, key=lambda t: t[1])[0]
    fine = np.geomspace(g0 / REFINE_FACTOR, g0 * REFINE_FACTOR, N_REFINE)
    candidates = coarse + [(float(g), cka(_block_rbf(A, A, gamma=g), K_bt))
                           for g in fine]
    best_g, best_c = max(candidates, key=lambda t: t[1])
    return float(best_g), float(best_c)


# -------------------------------------------------------------------- models
def model_specs():
    return [
        {
            "name": "chi2 60-D no PCA, no L1 (gamma,C)",
            "kind": "chi2", "gammas": _G_CHI_NO_L1, "cs": _C_CHI,
            "note": ("60-D, no PCA; NO L1 normalisation. gamma grid "
                     f"{_G_CHI_NO_L1} (rescaled from the full_dim L1 grid "
                     "because the no-L1 median chi2 distance is 20.1), C grid "
                     f"{_C_CHI} from full_dim.KERNELS['chi2']. The existing "
                     "80.90 is the L1-normalised kernel and is not comparable."),
        },
        {
            "name": "Laplacian 60-D no PCA (gamma,C)",
            "kind": "laplacian", "gammas": _G_LAP, "cs": _C_LAP,
            "note": ("60-D, no PCA; StandardScaler -> MinMax[0,pi]; gamma grid "
                     f"{_G_LAP} and C grid {_C_LAP} from "
                     "full_dim.KERNELS['laplacian']."),
        },
        {
            "name": "Single RBF 60-D (gamma=scale, C)",
            "kind": "rbf_scale", "cs": C_60,
            "note": ("60-D, no PCA; gamma = 1/(60*var(fit set)) recomputed on "
                     "each fit set; C grid {1,2} as in nested_repeats_60d."),
        },
        {
            "name": "Block RBF average 6x10-D (local gamma=scale, C)",
            "kind": "block_local", "cs": C_60,
            "note": ("60-D split into six 10-D blocks; gamma_b = "
                     "1/(10*var(block)) recomputed on each fit set; average "
                     "of six RBF kernels; C grid {1,2} as in block_control."),
        },
        {
            "name": "Block RBF matched gamma 6x10-D (CKA to BTQK, C)",
            "kind": "block_matched", "cs": C_60,
            "note": ("60-D split into six 10-D blocks; one global gamma per fit "
                     "set chosen by CKA between the block-RBF Gram and the "
                     "BTQK Gram (80-point coarse grid + 21-point +/-20% "
                     "refine, labels never used); C grid {1,2} as in "
                     "btqk_matched_block."),
        },
        {
            "name": "BTQK 6x10 qubit (C)",
            "kind": "btqk", "cs": C_60,
            "note": ("60-D split into six 10-D blocks; six 10-qubit fidelity "
                     "kernels averaged; C grid {1,2} as in "
                     "nested_repeats_60d / block_control."),
        },
    ]


PROTOCOL_TEXT = (
    "Outer: 10 partitions, StratifiedKFold(5, shuffle, seeds 42..51) on the "
    "145 training samples from data.make_split(seed 42); inner: "
    "StratifiedKFold(5, shuffle, seed 7). 63 holdout samples never used. "
    "P1: preprocessing fit once on the outer-train, reused for all five inner "
    "folds and for the outer score. P2: preprocessing refit on each "
    "inner-train for selection, then refit on the full outer-train for the "
    "outer score. Both protocols use the same preprocessing variant in every "
    "row: StandardScaler -> MinMax[0,pi], no PCA, no L1. Delta = P2-P1 paired "
    "by partition; 95% CI = percentile bootstrap, 10,000 paired resamples "
    "over the 10 partition pairs (partition/fold-split noise only; NOT a "
    "data-sampling interval)."
)


# --------------------------------------------------------------- fit context
class FitContext:
    """Preprocessing and data-dependent bandwidths for one fit set."""

    def __init__(self, prep, A):
        self.prep = prep
        self.A = A
        self.blocks = None
        self.block_gammas = None
        self.gamma = None
        self.cka = None


def _fit_context(spec, X_fit_raw):
    prep = Prep60().fit(X_fit_raw)
    A = prep.transform(X_fit_raw)
    ctx = FitContext(prep, A)
    kind = spec["kind"]
    if kind == "rbf_scale":
        ctx.gamma = gamma_scale_of(A)
    elif kind == "block_local":
        ctx.block_gammas = _local_block_gammas(A)
    elif kind == "block_matched":
        K_bt = _btqk_self(_btqk_blocks(A))
        ctx.gamma, ctx.cka = _match_gamma(A, K_bt)
    elif kind == "btqk":
        ctx.blocks = _btqk_blocks(A)
    return ctx


def _keys(spec):
    if spec["kind"] in ("chi2", "laplacian"):
        return [float(g) for g in spec["gammas"]]
    return [None]


def _grid(spec):
    if spec["kind"] in ("chi2", "laplacian"):
        return [{"gamma": float(g), "C": float(c)}
                for g in spec["gammas"] for c in spec["cs"]]
    return [{"C": float(c)} for c in spec["cs"]]


def _self_matrix(spec, ctx, key):
    kind = spec["kind"]
    if kind == "chi2":
        return chi2_kernel(ctx.A, ctx.A, key)
    if kind == "laplacian":
        return laplacian_kernel(ctx.A, ctx.A, key)
    if kind == "rbf_scale":
        return rbf_kernel(ctx.A, ctx.A, gamma=ctx.gamma)
    if kind == "block_local":
        return _block_rbf(ctx.A, ctx.A, gammas=ctx.block_gammas)
    if kind == "block_matched":
        return _block_rbf(ctx.A, ctx.A, gamma=ctx.gamma)
    if kind == "btqk":
        return _btqk_self(ctx.blocks)
    raise ValueError(kind)


def _cross_matrix(spec, ctx, B_raw, key):
    B = ctx.prep.transform(B_raw)
    kind = spec["kind"]
    if kind == "chi2":
        return chi2_kernel(B, ctx.A, key)
    if kind == "laplacian":
        return laplacian_kernel(B, ctx.A, key)
    if kind == "rbf_scale":
        return rbf_kernel(B, ctx.A, gamma=ctx.gamma)
    if kind == "block_local":
        return _block_rbf(B, ctx.A, gammas=ctx.block_gammas)
    if kind == "block_matched":
        return _block_rbf(B, ctx.A, gamma=ctx.gamma)
    if kind == "btqk":
        return _btqk_cross(ctx.blocks, B)
    raise ValueError(kind)


# ------------------------------------------------------------------ CV loops
def _inner_folds(y):
    inner = StratifiedKFold(config.INNER_SPLITS, shuffle=True,
                            random_state=config.INNER_SEED)
    return list(inner.split(np.zeros(len(y)), y))


def _param_key(params):
    return params.get("gamma", None)


def _select_p1(spec, ctx, y_tr, inner):
    """Select on inner-validation using the outer-train transform throughout."""
    grid = _grid(spec)
    matrices = {key: _self_matrix(spec, ctx, key) for key in _keys(spec)}
    scores = np.zeros(len(grid))
    for j, params in enumerate(grid):
        K = matrices[_param_key(params)]
        for itr, iva in inner:
            pred = SVC(kernel="precomputed", C=params["C"]).fit(
                K[np.ix_(itr, itr)], y_tr[itr]).predict(
                    K[np.ix_(iva, itr)])
            scores[j] += accuracy_score(y_tr[iva], pred)
    best = int(np.argmax(scores))
    return dict(grid[best]), float(scores[best] / len(inner))


def _select_p2(spec, X_tr_raw, y_tr, inner):
    """Each inner split refits preprocessing and all data-dependent bandwidths."""
    grid = _grid(spec)
    scores = np.zeros(len(grid))
    for itr, iva in inner:
        X_it = X_tr_raw[itr]
        X_iv = X_tr_raw[iva]
        y_it = y_tr[itr]
        y_iv = y_tr[iva]
        ctx_i = _fit_context(spec, X_it)
        for key in _keys(spec):
            K = _self_matrix(spec, ctx_i, key)
            K_va = _cross_matrix(spec, ctx_i, X_iv, key)
            for j, params in enumerate(grid):
                if _param_key(params) != key:
                    continue
                pred = SVC(kernel="precomputed", C=params["C"]).fit(
                    K, y_it).predict(K_va)
                scores[j] += accuracy_score(y_iv, pred)
    best = int(np.argmax(scores))
    return dict(grid[best]), float(scores[best] / len(inner))


def _pick_string(spec, params, ctx):
    kind = spec["kind"]
    c = params["C"]
    if kind in ("chi2", "laplacian"):
        return f"gamma={params['gamma']:g}, C={c:g}"
    if kind == "rbf_scale":
        return f"gamma={ctx.gamma:.4f}, C={c:g}"
    if kind == "block_matched":
        return f"gamma*={ctx.gamma:.4f}, C={c:g}"
    return f"C={c:g}"


def _fold_diag(spec, ctx, params):
    kind = spec["kind"]
    out = {"Selected C": float(params["C"])}
    if kind in ("chi2", "laplacian"):
        out["Selected gamma"] = float(params["gamma"])
    elif kind == "rbf_scale":
        out["Gamma"] = float(ctx.gamma)
    elif kind == "block_local":
        out["Mean block gamma"] = float(np.mean(ctx.block_gammas))
    elif kind == "block_matched":
        out["Matched gamma"] = float(ctx.gamma)
        out["CKA matched"] = float(ctx.cka)
    return out


def _score_outer(spec, ctx, X_raw, y, tr, va, params):
    K = _self_matrix(spec, ctx, _param_key(params))
    K_va = _cross_matrix(spec, ctx, X_raw[va], _param_key(params))
    pred = SVC(kernel="precomputed", C=params["C"]).fit(
        K, y[tr]).predict(K_va)
    return float(accuracy_score(y[va], pred) * 100), pred


def _run_partition(spec, X_raw, y, seed, protocol):
    """One model on one partition; returns fold rows and prediction rows."""
    outer = StratifiedKFold(config.N_SPLITS, shuffle=True, random_state=seed)
    fold_rows, pred_rows = [], []
    for fold, (tr, va) in enumerate(outer.split(X_raw, y)):
        y_tr = y[tr]
        inner = _inner_folds(y_tr)
        if protocol == "P1":
            ctx = _fit_context(spec, X_raw[tr])
            best, inner_mean = _select_p1(spec, ctx, y_tr, inner)
            pick = _pick_string(spec, best, ctx)
            acc, pred = _score_outer(spec, ctx, X_raw, y, tr, va, best)
        elif protocol == "P2":
            best, inner_mean = _select_p2(spec, X_raw[tr], y_tr, inner)
            ctx = _fit_context(spec, X_raw[tr])
            pick = _pick_string(spec, best, ctx)
            acc, pred = _score_outer(spec, ctx, X_raw, y, tr, va, best)
        else:
            raise ValueError(protocol)

        row = {
            "Model": spec["name"], "Protocol": protocol,
            "Seed": int(seed), "Fold": int(fold),
            "Accuracy (%)": acc,
            "Inner val mean (%)": inner_mean * 100,
            "Pick": pick,
        }
        row.update(_fold_diag(spec, ctx, best))
        fold_rows.append(row)
        for i, idx in enumerate(va):
            pred_rows.append({
                "Model": spec["name"], "Protocol": protocol,
                "Seed": int(seed), "Fold": int(fold),
                "Sample index": int(idx),
                "y_true": int(y[idx]), "y_pred": int(pred[i]),
                "Correct": int(y[idx] == pred[i]),
            })
    return fold_rows, pred_rows


# ---------------------------------------------------------------- statistics
def _seed_block(folds, model, protocol):
    """(per-seed means, per-seed fold lists, per-seed pick lists)."""
    sub = folds[(folds["Model"] == model) & (folds["Protocol"] == protocol)]
    means, per_fold, picks = [], [], []
    for seed in SEEDS:
        g = sub[sub["Seed"] == seed].sort_values("Fold")
        if len(g) != config.N_SPLITS:
            raise RuntimeError(f"{model} {protocol} seed={seed}: {len(g)} folds")
        means.append(float(g["Accuracy (%)"].mean()))
        per_fold.append([round(float(v), 2) for v in g["Accuracy (%)"]])
        picks.append(list(g["Pick"]))
    return np.asarray(means, dtype=float), per_fold, picks


def _delta_ci(deltas):
    d = np.asarray(deltas, dtype=float)
    if len(d) == BOOT_IDX.shape[1]:
        boot = d[BOOT_IDX].mean(axis=1)
    else:
        rng = np.random.default_rng(BOOTSTRAP_SEED)
        idx = rng.integers(0, len(d), size=(N_BOOT, len(d)))
        boot = d[idx].mean(axis=1)
    return {
        "mean": float(d.mean()),
        "lo": float(np.percentile(boot, 2.5)),
        "hi": float(np.percentile(boot, 97.5)),
        "se": float(boot.std(ddof=1)),
    }


def _fmt_list(values):
    """Compact string for a list of lists, rounded for readability."""
    if isinstance(values, np.ndarray):
        values = values.tolist()
    if values and isinstance(values[0], (list, tuple)):
        return str([[round(float(v), 2) if isinstance(v, (int, float)) else v
                     for v in row] for row in values])
    return str([round(float(v), 2) if isinstance(v, (int, float)) else v
                for v in values])


# --------------------------------------------------------- legacy/diagnostics
def _legacy_chi2_p1(prep_cls, gammas, X_raw, y, protocol="P1"):
    """Run the chi2 row under a given preprocessing and gamma grid (P1)."""
    spec = {"kind": "chi2", "gammas": [float(g) for g in gammas],
            "cs": [float(c) for c in _C_CHI]}
    per_seed = []
    for seed in SEEDS:
        outer = StratifiedKFold(config.N_SPLITS, shuffle=True,
                                random_state=seed)
        accs = []
        for tr, va in outer.split(X_raw, y):
            prep = prep_cls().fit(X_raw[tr])
            A = prep.transform(X_raw[tr])
            B = prep.transform(X_raw[va])
            yt = y[tr]
            inner = _inner_folds(yt)
            grid = _grid(spec)
            scores = np.zeros(len(grid))
            mats = {float(g): chi2_kernel(A, A, g) for g in gammas}
            for j, params in enumerate(grid):
                K = mats[params["gamma"]]
                for itr, iva in inner:
                    pred = SVC(kernel="precomputed", C=params["C"]).fit(
                        K[np.ix_(itr, itr)], yt[itr]).predict(
                            K[np.ix_(iva, itr)])
                    scores[j] += accuracy_score(yt[iva], pred)
            best = grid[int(np.argmax(scores))]
            pred = SVC(kernel="precomputed", C=best["C"]).fit(
                mats[best["gamma"]], yt).predict(
                    chi2_kernel(B, A, best["gamma"]))
            accs.append(accuracy_score(y[va], pred) * 100)
        per_seed.append(float(np.mean(accs)))
    return np.asarray(per_seed, dtype=float)


def _backend_check():
    """Closed-form 10-qubit statevector vs the existing PennyLane block kernel."""
    rng = np.random.default_rng(20261217)
    X = rng.uniform(0, np.pi, size=(4, config.N_BLOCKS
                                    * config.QUBITS_PER_BLOCK))
    K_fast = _btqk_self(_btqk_blocks(X))
    K_ref = block_kernel(X, X[:1])[0]
    diff_self = float(np.abs(K_fast - K_ref).max())

    X2 = rng.uniform(0, np.pi, size=(3, config.N_BLOCKS
                                     * config.QUBITS_PER_BLOCK))
    cross_fast = _btqk_cross(_btqk_blocks(X), X2)
    cross_ref = block_kernel(X, X2)[1]
    diff_cross = float(np.abs(cross_fast - cross_ref).max())
    if max(diff_self, diff_cross) > 1e-9:
        raise RuntimeError(f"BTQK state backend mismatch: self {diff_self:.2e}, "
                           f"cross {diff_cross:.2e}")
    return diff_self, diff_cross


# ------------------------------------------------------------- reproduction
def _existing_reference(spec_name):
    """Read the existing P1 CSV row this model should reproduce, if any."""
    refs = {
        "Laplacian 60-D no PCA (gamma,C)": (
            config.RESULTS_READ_DIR / "nested_repeats_60d_results.csv",
            "Laplacian (60-D)"),
        "Single RBF 60-D (gamma=scale, C)": (
            config.RESULTS_READ_DIR / "nested_repeats_60d_results.csv",
            "Single RBF 60-D (gamma=scale)"),
        "Block RBF average 6x10-D (local gamma=scale, C)": (
            config.RESULTS_READ_DIR / "nested_repeats_60d_results.csv",
            "Block RBF (average, 6×10-D)"),
        "BTQK 6x10 qubit (C)": (
            config.RESULTS_READ_DIR / "nested_repeats_60d_results.csv",
            "BTQK (6×10 qubit)"),
        "Block RBF matched gamma 6x10-D (CKA to BTQK, C)": (
            config.RESULTS_READ_DIR / "btqk_matched_block.csv",
            "Block RBF (6×10-D, global γ CKA-matched to BTQK), C∈{1,2}"),
    }
    ref = refs.get(spec_name)
    if ref is None:
        return None, None, None
    path, label = ref
    if not path.exists():
        return None, None, None
    df = pd.read_csv(path)
    hit = df[df["Model"] == label]
    if len(hit) != 1:
        return None, None, None
    return (float(hit.iloc[0]["Mean across seeds (%)"]),
            float(hit.iloc[0]["SD across seeds (%)"]),
            hit.iloc[0]["Per-seed means"])


def _build_summary(folds_df, l1_scores, literal_scores, runtime_rows):
    """One table row per model from the per-fold records."""
    rows = []
    for spec in model_specs():
        name = spec["name"]
        p1, p1_folds, p1_picks = _seed_block(folds_df, name, "P1")
        p2, p2_folds, p2_picks = _seed_block(folds_df, name, "P2")
        d = p2 - p1
        ds = _delta_ci(d)

        note = f"{spec['note']} {PREP_NOTE}"
        if spec["kind"] == "chi2":
            note += (
                " Legacy check: L1 rows + full_dim gamma grid under P1 give "
                f"{float(np.mean(l1_scores)):.2f} (the existing 80.90); the "
                "literal full_dim gamma grid on no-L1 rows gives "
                f"{float(np.mean(literal_scores)):.2f}, i.e. the kernel is "
                "the identity, so the gamma grid was rescaled to the no-L1 "
                "distance scale. The 80.90 value is not comparable and is not "
                "reused.")
        elif spec["kind"] == "block_matched":
            gammas = folds_df[(folds_df["Model"] == name)
                              & (folds_df["Protocol"] == "P2")
                              ]["Matched gamma"].to_numpy(dtype=float)
            note += (f" P2 matched gamma* across folds: "
                     f"{gammas.min():.4f}..{gammas.max():.4f} "
                     f"(mean {gammas.mean():.4f}).")

        ref_mean, ref_sd, ref_per = _existing_reference(name)
        check = "no existing P1 CSV row"
        if spec["kind"] == "chi2":
            check = (
                f"existing 80.90 ± 2.39 is L1-normalised rows + full_dim "
                f"gamma grid; reproduced here with L1 at "
                f"{float(np.mean(l1_scores)):.2f} ± "
                f"{float(np.std(l1_scores)):.2f}. No-L1 P1 is "
                f"{p1.mean():.2f} ± {p1.std():.2f}; the two are different "
                "kernels and 80.90 is not reused.")
        elif spec["kind"] == "block_local":
            check = (
                f"existing P1 {ref_mean:.2f} ± {ref_sd:.2f}; this P1 "
                f"{p1.mean():.2f} ± {p1.std():.2f}. Mean matches, per-seed "
                "values differ: nested_repeats_60d._nested_block computes the "
                "outer cross-kernel with per-block gammas taken from the "
                "outer-validation matrix (first argument of _block_rbf), a "
                "validation-feature leak. This run derives them from the "
                "outer-train, as P1 requires.")
        elif ref_mean is not None:
            exp_per = np.asarray(
                [float(v) for v in ref_per.strip("[]").split(",")], dtype=float)
            diff_mean = abs(ref_mean - float(p1.mean()))
            diff_per = float(np.max(np.abs(exp_per - p1)))
            check = (f"existing P1 {ref_mean:.2f} ± {ref_sd:.2f}; "
                     f"this P1 {p1.mean():.2f}; |mean diff| {diff_mean:.3f} pp, "
                     f"per-seed max |diff| {diff_per:.3f} pp")
            if diff_mean > 0.011 or diff_per > 0.011:
                check += " [MISMATCH]"

        rows.append({
            "Model": name,
            "P1 mean (%)": round(float(p1.mean()), 2),
            "P1 SD (%)": round(float(p1.std()), 2),
            "P2 mean (%)": round(float(p2.mean()), 2),
            "P2 SD (%)": round(float(p2.std()), 2),
            "Delta P2-P1 (pp)": round(ds["mean"], 2),
            "CI low (pp)": round(ds["lo"], 2),
            "CI high (pp)": round(ds["hi"], 2),
            "Bootstrap SE (pp)": round(ds["se"], 2),
            "Delta CI type": ("paired percentile bootstrap over 10 partition "
                              "pairs (10,000 resamples); partition/fold-split "
                              "noise only, not data sampling"),
            "N partitions": len(SEEDS),
            "P1 per-seed means (%)": _fmt_list(p1),
            "P2 per-seed means (%)": _fmt_list(p2),
            "P1 per-seed folds (%)": _fmt_list(p1_folds),
            "P2 per-seed folds (%)": _fmt_list(p2_folds),
            "P1 picks per seed": str(p1_picks),
            "P2 picks per seed": str(p2_picks),
            "P1 check (existing CSV)": check,
            "Runtime P1+P2 (s)": round(
                float(sum(r["Runtime (s)"] for r in runtime_rows
                          if r["Model"] == name)), 1),
            "Protocol": PROTOCOL_TEXT,
            "Note": note,
        })
    return rows


# --------------------------------------------------------------------- main
def run():
    t0 = time.perf_counter()
    X, y = data.load_raw()
    split = data.make_split(X, y)
    Xr, yr = split.X_train_raw, split.y_train
    print(config.SEP)
    print("  P1 vs P2 — 60-D AND BTQK/BLOCK MODELS (10 partitions)")
    print(config.SEP)
    print(f"  {len(yr)} train samples; outer seeds {SEEDS[0]}..{SEEDS[-1]}; "
          f"inner {config.INNER_SPLITS}-fold seed {config.INNER_SEED}")
    print(f"  Prep: {PREP_NOTE}")
    print("  chi2: no L1 (the existing 80.90 used L1 and is not reused).\n")

    d_self, d_cross = _backend_check()
    print(f"  BTQK state backend check: self Gram max|diff|={d_self:.2e}, "
          f"cross max|diff|={d_cross:.2e}\n")

    specs = model_specs()
    fold_rows, pred_rows, runtime_rows = [], [], []
    for spec in specs:
        for protocol in ("P1", "P2"):
            t_model = time.perf_counter()
            per_seed, pick_rows = [], []
            for seed in SEEDS:
                folds, preds = _run_partition(
                    spec, Xr, yr, seed, protocol)
                per_seed.append(float(np.mean(
                    [f["Accuracy (%)"] for f in folds])))
                fold_rows.extend(folds)
                pred_rows.extend(preds)
                print(f"  {spec['name']:52s} {protocol} seed={seed}  "
                      f"{per_seed[-1]:6.2f}", flush=True)
            runtime = time.perf_counter() - t_model
            runtime_rows.append({
                "Model": spec["name"], "Protocol": protocol,
                "Runtime (s)": round(runtime, 1),
                "Mean (%)": round(float(np.mean(per_seed)), 2),
            })
            # Write incrementally so a long run leaves usable artifacts.
            pd.DataFrame(fold_rows).to_csv(
                config.RESULTS_DIR / "_p2_60d_btqk_folds_tmp.csv", index=False)
            pd.DataFrame(pred_rows).to_csv(PREDICTIONS_PATH, index=False)
            print(f"  => {spec['name']:52s} {protocol} "
                  f"{runtime_rows[-1]['Mean (%)']:6.2f}  ({runtime:.1f}s)\n",
                  flush=True)

    folds_df = pd.DataFrame(fold_rows)
    preds_df = pd.DataFrame(pred_rows)

    # Legacy L1 check and literal no-L1 grid check for the chi2 row.
    print("  chi2 diagnostics:")
    l1_scores = _legacy_chi2_p1(L1Prep, _G_CHI_L1, Xr, yr)
    literal_scores = _legacy_chi2_p1(Prep60, _G_CHI_L1, Xr, yr)
    print(f"    L1 rows + full_dim gamma grid (P1): "
          f"{float(np.mean(l1_scores)):.2f} ± {float(np.std(l1_scores)):.2f}")
    print(f"    no-L1 rows + literal full_dim gamma grid (P1): "
          f"{float(np.mean(literal_scores)):.2f} ± "
          f"{float(np.std(literal_scores)):.2f}  (identity kernel)")
    print()

    rows = _build_summary(folds_df, l1_scores, literal_scores, runtime_rows)
    summary = pd.DataFrame(rows)
    summary.to_csv(RESULTS_PATH, index=False)
    preds_df.to_csv(PREDICTIONS_PATH, index=False)
    tmp = config.RESULTS_DIR / "_p2_60d_btqk_folds_tmp.csv"
    if tmp.exists():
        tmp.unlink()

    _validate(summary, folds_df, preds_df)
    print(config.SEP)
    print("  TABLE")
    print(config.SEP)
    print(summary[["Model", "P1 mean (%)", "P2 mean (%)", "Delta P2-P1 (pp)",
                   "CI low (pp)", "CI high (pp)"]].to_string(index=False))
    print(f"\n  total runtime: {time.perf_counter() - t0:.1f} s")
    print(f"  -> {RESULTS_PATH}")
    print(f"  -> {PREDICTIONS_PATH}")


def _validate(summary, folds, preds):
    problems = []
    if len(summary) != len(model_specs()):
        problems.append(f"summary has {len(summary)} rows")

    numeric = ["P1 mean (%)", "P1 SD (%)", "P2 mean (%)", "P2 SD (%)",
               "Delta P2-P1 (pp)", "CI low (pp)", "CI high (pp)",
               "Bootstrap SE (pp)", "N partitions"]
    for col in numeric:
        if summary[col].isna().any():
            problems.append(f"NaN in {col}")
    if (summary["N partitions"] != len(SEEDS)).any():
        problems.append("N partitions != 10")
    if (summary["P1 SD (%)"].isna() | summary["P2 SD (%)"].isna()).any():
        problems.append("NaN SD")

    counts = (folds.groupby(["Model", "Protocol"])["Seed"]
              .nunique().reset_index(name="n"))
    if len(counts) != len(model_specs()) * 2:
        problems.append("missing model x protocol block")
    if (counts["n"] != len(SEEDS)).any():
        problems.append("a model x protocol has != 10 partitions")
    per_seed_folds = (folds.groupby(["Model", "Protocol", "Seed"])
                      .size().reset_index(name="n"))
    if (per_seed_folds["n"] != config.N_SPLITS).any():
        problems.append("a model x protocol x seed has != 5 folds")

    n = len(data.make_split(*data.load_raw()).y_train)
    for (model, protocol, seed), g in preds.groupby(
            ["Model", "Protocol", "Seed"]):
        idx = np.sort(g["Sample index"].values)
        if len(idx) != n or not np.array_equal(idx, np.arange(n)):
            problems.append(f"{model} {protocol} seed={seed}: "
                            f"{len(idx)} rows, {len(np.unique(idx))} unique")
        sizes = g.groupby("Fold").size()
        if not (sizes == n // config.N_SPLITS).all():
            problems.append(f"{model} {protocol} seed={seed}: fold sizes "
                            f"{sizes.tolist()}")
    if problems:
        raise RuntimeError("Validation failed:\n" + "\n".join(problems))
    print(f"  validation OK: {len(summary)} models x 2 protocols x "
          f"{len(SEEDS)} partitions x {config.N_SPLITS} folds; no NaN; "
          f"{len(preds)} prediction rows, {n} unique samples per "
          f"model x protocol x seed.")


if __name__ == "__main__":
    run()
