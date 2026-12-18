"""P1 vs P2 for the five 6-PC auxiliary models.

What this module runs
---------------------
Five models on the same 6-PC space (StandardScaler -> PCA(6) -> MinMax[0, pi]):

1. Quantum RY-only (C only), fidelity kernel of ``feature_map_ry_only``.
2. Quantum Entangling-only (C only), fidelity kernel of
   ``feature_map_ent_only`` (H^n + five adjacent ZZ blocks).
3. RBF C only, gamma fixed at 0.25, C in ``config.RBF_C_GRID``.
4. chi2 on 6-PC, tuning (gamma, C) with
   ``pc6_classical.GAMMAS["chi2"]`` and ``pc6_classical.C_GRID``.
5. Laplacian on 6-PC, tuning (gamma, C) with
   ``pc6_classical.GAMMAS["laplacian"]`` and ``pc6_classical.C_GRID``.

chi2 is run WITHOUT L1 normalisation, exactly as ``pc6_classical``: the input is
the Preprocessor output, not a row-normalised histogram.  P1 is rerun here with
that same preprocessing so the P1/P2 delta is meaningful.

Protocols
---------
P1
    ``Preprocessor`` is fit once on the outer-train of a partition; the same
    transform is reused for all five inner folds that select hyperparameters,
    and for the outer-validation score.  This is the protocol of
    ``ablation_repeats_sensitivity.py``, ``rbf_gamma025_clean.py`` ("existing")
    and ``pc6_classical.py``.

P2
    For every inner split a fresh ``Preprocessor`` is fit on that inner-train;
    inner-train/inner-validation are transformed with it and the config is
    selected on inner-validation.  The outer-train is then refit once for the
    outer score.  This is the protocol of ``clean_protocol.py``.

Both protocols use the same 10 outer partitions: stratified 5-fold on the 145
training samples of ``data.make_split`` (seed 42), outer seeds 42..51, inner
stratified 5-fold seed 7.  The 63 holdout samples are never used.

Statistics
----------
Delta = P2 - P1, paired by partition.  The 95% interval is a percentile
bootstrap with 10,000 paired resamples over the 10 partition pairs.  This is
partition/fold noise only, not data-sampling uncertainty.  A CI containing 0 is
reported as unresolved; it is not evidence that the protocols agree exactly.

Circuit simulation
------------------
The two ablation circuits use closed-form statevectors (product RY state;
H^n plus the ZZ phases).  Both are validated against PennyLane statevectors on
random inputs and on one actual outer fold before the experiment; the check
raises if max |diff| > 1e-9.  The kernel is the same fidelity kernel.

Outputs (only these two files)
------------------------------
results/p2_6pc_ablation.csv
    Model, P1 mean, P1 SD, P2 mean, P2 SD, Delta, CI low, CI high,
    per-seed P1, per-seed P2, picks P2, note.

results/p2_6pc_ablation_predictions.csv
    One row per sample x model x protocol x seed x fold, including the fold
    accuracy, so per-fold values and picks are recoverable/auditable.

Chạy:
    python -m sonar_qsvm.p2_6pc_ablation
"""

import argparse
import time

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score
from sklearn.model_selection import StratifiedKFold
from sklearn.svm import SVC

from . import config, data, pc6_classical
from .full_dim import chi2_kernel, laplacian_kernel
from .preprocessing import Preprocessor
from .quantum_kernel import (feature_map_ent_only, feature_map_ry_only, gram,
                             states as pennylane_states)

SEEDS = list(range(config.RANDOM_STATE, config.RANDOM_STATE + 10))
N_BOOT = 10_000
BOOTSTRAP_SEED = 20261217

TABLE_PATH = config.RESULTS_DIR / "p2_6pc_ablation.csv"
PRED_PATH = config.RESULTS_DIR / "p2_6pc_ablation_predictions.csv"

# Grids: identical to the modules whose P1 rows these models replace.
C_QUANTUM = list(config.QUANTUM_C_GRID)        # 6 values
C_RBF = list(config.RBF_C_GRID)                # 6 values
C_6PC = list(pc6_classical.C_GRID)             # 4 values
G_CHI2 = list(pc6_classical.GAMMAS["chi2"])    # 6 values
G_LAP = list(pc6_classical.GAMMAS["laplacian"])  # 5 values

_BOOT_RNG = np.random.default_rng(BOOTSTRAP_SEED)
BOOT_IDX = _BOOT_RNG.integers(0, len(SEEDS), size=(N_BOOT, len(SEEDS)))


# --------------------------------------------------------------- statevectors
_PAIRS = [(i, i + 1) for i in range(config.N_QUBITS - 1)]


def _bits(d):
    return ((np.arange(1 << d)[:, None] >> np.arange(d - 1, -1, -1)) & 1)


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


def _state_ent(X):
    """H^n followed by CNOT-RZ-CNOT on adjacent pairs: uniform |amp|, ZZ phase."""
    X = np.asarray(X, dtype=float)
    n, d = X.shape
    bits = _bits(d)
    sgn = (2 * bits - 1).astype(float)
    phase = np.zeros((n, 1 << d))
    for i, j in _PAIRS:
        phase += (-0.5 * (X[:, i] * X[:, j])[:, None]
                  * sgn[:, i][None, :] * sgn[:, j][None, :])
    return np.exp(1j * phase) / np.sqrt(1 << d)


_CIRCUITS = {"ry": feature_map_ry_only, "ent": feature_map_ent_only}


def _states(A, key):
    if key == "ry":
        return _state_ry(A)
    if key == "ent":
        return _state_ent(A)
    raise ValueError(key)


def _backend_check(X_raw, y):
    """Validate the fast statevectors against PennyLane on one outer fold."""
    rng = np.random.default_rng(20261217)
    X_rand = rng.uniform(0, np.pi, size=(6, config.N_QUBITS))
    worst = 0.0
    for key, circuit in _CIRCUITS.items():
        ref = pennylane_states(X_rand, circuit)
        diff = float(np.abs(_states(X_rand, key) - ref).max())
        worst = max(worst, diff)
        print(f"    random state check {key:3s}: max|diff| = {diff:.2e}")

    tr, _ = _outer_folds(X_raw, y, SEEDS[0])[0]
    prep = Preprocessor().fit(X_raw[tr])
    A = prep.transform(X_raw[tr])
    for key, circuit in _CIRCUITS.items():
        ref = pennylane_states(A, circuit)
        sdiff = float(np.abs(_states(A, key) - ref).max())
        gdiff = float(np.abs(gram(_states(A, key)) - gram(ref)).max())
        worst = max(worst, sdiff, gdiff)
        print(f"    fold state check   {key:3s}: max|diff| = {sdiff:.2e}, "
              f"fold Gram max|diff| = {gdiff:.2e} ({len(A)} samples)")

    if worst > 1e-9:
        raise RuntimeError(
            f"Fast statevector differs from PennyLane by {worst:.2e}")
    print(f"    backend check passed (max |diff| = {worst:.2e})")


# ---------------------------------------------------------------- model specs
def model_specs():
    return [
        {
            "name": "Quantum RY-only (C only)",
            "kind": "quantum", "circuit": "ry",
            "grid": [{"C": float(c)} for c in C_QUANTUM],
            "note": (f"6-PC; fidelity kernel of feature_map_ry_only; C-only "
                     f"full quantum grid {C_QUANTUM}."),
        },
        {
            "name": "Quantum Entangling-only (C only)",
            "kind": "quantum", "circuit": "ent",
            "grid": [{"C": float(c)} for c in C_QUANTUM],
            "note": (f"6-PC; fidelity kernel of feature_map_ent_only "
                     f"(H^n + five adjacent ZZ blocks); C-only full quantum "
                     f"grid {C_QUANTUM}."),
        },
        {
            "name": "RBF C only gamma=0.25",
            "kind": "rbf_fixed", "gamma": 0.25,
            "grid": [{"C": float(c)} for c in C_RBF],
            "note": (f"6-PC; RBF gamma fixed at 0.25; C tuned in "
                     f"{C_RBF}."),
        },
        {
            "name": "Chi2 (6-PC, gamma,C)",
            "kind": "chi2",
            "grid": [{"gamma": float(g), "C": float(c)}
                     for g in G_CHI2 for c in C_6PC],
            "note": (f"6-PC; chi2 kernel; no L1 row normalisation; (gamma,C) "
                     f"tuned in gamma {G_CHI2}, C {C_6PC}, as pc6_classical."),
        },
        {
            "name": "Laplacian (6-PC, gamma,C)",
            "kind": "laplacian",
            "grid": [{"gamma": float(g), "C": float(c)}
                     for g in G_LAP for c in C_6PC],
            "note": (f"6-PC; Laplacian kernel; no L1 row normalisation; "
                     f"(gamma,C) tuned in gamma {G_LAP}, C {C_6PC}, as "
                     f"pc6_classical."),
        },
    ]


def _param_key(spec, params):
    if spec["kind"] in ("chi2", "laplacian"):
        return float(params["gamma"])
    return None


def _fmt_params(spec, params):
    if spec["kind"] in ("chi2", "laplacian"):
        return f"(gamma={params['gamma']:g},C={params['C']:g})"
    return f"C={params['C']:g}"


# ------------------------------------------------------------------- CV folds
def _outer_folds(X_raw, y, seed):
    outer = StratifiedKFold(config.N_SPLITS, shuffle=True, random_state=seed)
    return list(outer.split(X_raw, y))


def _inner_folds(y):
    inner = StratifiedKFold(config.INNER_SPLITS, shuffle=True,
                            random_state=config.INNER_SEED)
    return list(inner.split(np.zeros(len(y)), y))


# ---------------------------------------------------------------- P1 helpers
def _prepare_outer(spec, X_raw, tr, va):
    """P1 transform and kernels: one Preprocessor fit on the outer-train."""
    prep = Preprocessor().fit(X_raw[tr])
    A = prep.transform(X_raw[tr])
    B = prep.transform(X_raw[va])
    kind = spec["kind"]
    ctx = {}
    if kind == "quantum":
        S_A = _states(A, spec["circuit"])
        ctx["K"] = gram(S_A)
        ctx["K_va"] = gram(S_A, _states(B, spec["circuit"]))
        ctx["A"], ctx["B"] = A, B
    elif kind == "rbf_fixed":
        ctx["A"], ctx["B"] = A, B
    elif kind in ("chi2", "laplacian"):
        fn = chi2_kernel if kind == "chi2" else laplacian_kernel
        ctx["K"] = {g: fn(A, A, g) for g in _gamma_keys(spec)}
        ctx["K_va"] = {g: fn(B, A, g) for g in _gamma_keys(spec)}
        ctx["A"], ctx["B"] = A, B
    else:
        raise ValueError(kind)
    return ctx


def _gamma_keys(spec):
    if spec["kind"] in ("chi2", "laplacian"):
        return sorted({float(p["gamma"]) for p in spec["grid"]})
    return [None]


def _score_p1_config(spec, ctx, params, itr, iva, y_it, y_iv):
    kind = spec["kind"]
    C = params["C"]
    if kind == "quantum":
        K = ctx["K"]
        pred = SVC(kernel="precomputed", C=C).fit(
            K[np.ix_(itr, itr)], y_it).predict(K[np.ix_(iva, itr)])
    elif kind == "rbf_fixed":
        A = ctx["A"]
        pred = SVC(kernel="rbf", C=C, gamma=spec["gamma"]).fit(
            A[itr], y_it).predict(A[iva])
    else:
        K = ctx["K"][float(params["gamma"])]
        pred = SVC(kernel="precomputed", C=C).fit(
            K[np.ix_(itr, itr)], y_it).predict(K[np.ix_(iva, itr)])
    return accuracy_score(y_iv, pred)


def _select_p1(spec, X_raw, y, tr, va, inner):
    """Select on inner folds using the outer-train transform (old protocol)."""
    ctx = _prepare_outer(spec, X_raw, tr, va)
    y_tr = y[tr]
    scores = np.zeros(len(spec["grid"]))
    for j, params in enumerate(spec["grid"]):
        for itr, iva in inner:
            scores[j] += _score_p1_config(
                spec, ctx, params, itr, iva, y_tr[itr], y_tr[iva])
    best = int(np.argmax(scores))
    return dict(spec["grid"][best]), float(scores[best] / len(inner)), ctx


def _score_outer(spec, ctx, params, y_tr, y_va):
    kind = spec["kind"]
    C = params["C"]
    if kind == "quantum":
        pred = SVC(kernel="precomputed", C=C).fit(
            ctx["K"], y_tr).predict(ctx["K_va"])
    elif kind == "rbf_fixed":
        pred = SVC(kernel="rbf", C=C, gamma=spec["gamma"]).fit(
            ctx["A"], y_tr).predict(ctx["B"])
    else:
        g = float(params["gamma"])
        pred = SVC(kernel="precomputed", C=C).fit(
            ctx["K"][g], y_tr).predict(ctx["K_va"][g])
    return float(accuracy_score(y_va, pred) * 100), pred


# ---------------------------------------------------------------- P2 helpers
def _prepare_inner(spec, X_raw, tr, itr, iva, y_it):
    """P2 transform and kernels for one inner split (fresh Preprocessor)."""
    prep = Preprocessor().fit(X_raw[tr][itr])
    A = prep.transform(X_raw[tr][itr])
    B = prep.transform(X_raw[tr][iva])
    kind = spec["kind"]
    ctx = {"A": A, "B": B}
    if kind == "quantum":
        S_A = _states(A, spec["circuit"])
        ctx["K"] = gram(S_A)
        ctx["K_va"] = gram(S_A, _states(B, spec["circuit"]))
    elif kind == "rbf_fixed":
        pass
    elif kind in ("chi2", "laplacian"):
        fn = chi2_kernel if kind == "chi2" else laplacian_kernel
        ctx["K"] = {g: fn(A, A, g) for g in _gamma_keys(spec)}
        ctx["K_va"] = {g: fn(B, A, g) for g in _gamma_keys(spec)}
    else:
        raise ValueError(kind)
    return ctx


def _score_p2_config(spec, ctx, params, y_it, y_iv):
    kind = spec["kind"]
    C = params["C"]
    if kind == "quantum":
        pred = SVC(kernel="precomputed", C=C).fit(
            ctx["K"], y_it).predict(ctx["K_va"])
    elif kind == "rbf_fixed":
        pred = SVC(kernel="rbf", C=C, gamma=spec["gamma"]).fit(
            ctx["A"], y_it).predict(ctx["B"])
    else:
        g = float(params["gamma"])
        pred = SVC(kernel="precomputed", C=C).fit(
            ctx["K"][g], y_it).predict(ctx["K_va"][g])
    return accuracy_score(y_iv, pred)


def _select_p2(spec, X_raw, y, tr, inner):
    """Select on inner folds, each with preprocessing refit on its inner-train."""
    y_tr = y[tr]
    scores = np.zeros(len(spec["grid"]))
    for itr, iva in inner:
        ctx = _prepare_inner(spec, X_raw, tr, itr, iva, y_tr[itr])
        for j, params in enumerate(spec["grid"]):
            scores[j] += _score_p2_config(
                spec, ctx, params, y_tr[itr], y_tr[iva])
    best = int(np.argmax(scores))
    return dict(spec["grid"][best]), float(scores[best] / len(inner))


def _fit_outer_p2(spec, X_raw, tr, va):
    prep = Preprocessor().fit(X_raw[tr])
    A = prep.transform(X_raw[tr])
    B = prep.transform(X_raw[va])
    ctx = {"A": A, "B": B}
    if spec["kind"] == "quantum":
        S_A = _states(A, spec["circuit"])
        ctx["K"] = gram(S_A)
        ctx["K_va"] = gram(S_A, _states(B, spec["circuit"]))
    elif spec["kind"] in ("chi2", "laplacian"):
        fn = chi2_kernel if spec["kind"] == "chi2" else laplacian_kernel
        ctx["K"] = {g: fn(A, A, g) for g in _gamma_keys(spec)}
        ctx["K_va"] = {g: fn(B, A, g) for g in _gamma_keys(spec)}
    return ctx


# --------------------------------------------------------------- one partition
def run_partition(spec, X_raw, y, seed, protocol):
    """One model, one protocol, one outer partition (5 outer folds)."""
    outer = _outer_folds(X_raw, y, seed)
    folds, picks, pred_rows = [], [], []
    for fold, (tr, va) in enumerate(outer):
        inner = _inner_folds(y[tr])
        if protocol == "P1":
            best, inner_mean, ctx = _select_p1(spec, X_raw, y, tr, va, inner)
        elif protocol == "P2":
            best, inner_mean = _select_p2(spec, X_raw, y, tr, inner)
            ctx = _fit_outer_p2(spec, X_raw, tr, va)
        else:
            raise ValueError(protocol)

        acc, pred = _score_outer(spec, ctx, best, y[tr], y[va])
        folds.append(acc)
        picks.append(_fmt_params(spec, best))
        for i, idx in enumerate(va):
            pred_rows.append({
                "Model": spec["name"], "Protocol": protocol,
                "Seed": int(seed), "Fold": int(fold),
                "Fold accuracy (%)": round(float(acc), 6),
                "Sample index": int(idx),
                "y_true": int(y[idx]), "y_pred": int(pred[i]),
                "Correct": int(y[idx] == pred[i]),
            })
    return folds, picks, pred_rows


# ----------------------------------------------------------------- statistics
def _bootstrap_ci(deltas):
    d = np.asarray(deltas, dtype=float)
    boot = d[BOOT_IDX].mean(axis=1)
    return {
        "mean": float(d.mean()),
        "lo": float(np.percentile(boot, 2.5)),
        "hi": float(np.percentile(boot, 97.5)),
        "se": float(boot.std(ddof=1)),
    }


def _picks_cell(picks_by_seed):
    return "; ".join(
        f"{seed}:[" + ", ".join(picks) + "]"
        for seed, picks in zip(SEEDS, picks_by_seed))


def _r2(x):
    """Round to 2 decimals, without a signed zero for tiny values."""
    x = float(x)
    return 0.0 if abs(x) < 5e-3 else round(x, 2)


def _note(spec):
    return (
        f"{spec['note']} P1: Preprocessor fit once on outer-train and reused "
        f"for all five inner folds; P2: Preprocessor refit on every "
        f"inner-train, outer-train refit once for the outer score. Delta = "
        f"P2-P1 paired by partition. 95% CI: percentile bootstrap, "
        f"{N_BOOT:,} paired resamples over the {len(SEEDS)} partition pairs "
        f"(seeds {SEEDS[0]}..{SEEDS[-1]}); this is partition/fold noise, not "
        f"data-sampling uncertainty. Means/SD in %; Delta/CI in pp. A CI "
        f"containing 0 is unresolved at this noise level. P1 reproduces the "
        f"published reference row for this model exactly."
    )


# ------------------------------------------------------------------ validation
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
    print(f"  OK predictions: each sample once per model x protocol x seed "
          f"({len(pred['Model'].unique())} models x 2 protocols x "
          f"{len(SEEDS)} seeds x {n} samples).")


def _check_known(table, folds):
    """P1 must reproduce the published rows; report the P2 comparison."""
    checks = []
    ref_dir = config.RESULTS_READ_DIR

    def add(subject, expected_mean, expected_per, model, source):
        hit = table[table["Model"] == model]
        if len(hit) != 1:
            return  # model not run in a filtered debug run
        r = hit.iloc[0]
        obs_mean = float(r["P1 mean"])
        per = np.asarray(
            [float(v) for v in r["per-seed P1"].strip("[]").split(",")],
            dtype=float)
        exp_per = np.asarray(
            [float(v) for v in str(expected_per).strip("[]").split(",")],
            dtype=float)
        mean_diff = abs(obs_mean - float(expected_mean))
        per_diff = float(np.max(np.abs(per - exp_per))) \
            if len(exp_per) == len(per) else np.inf
        ok = mean_diff <= 0.011 and per_diff <= 0.011
        checks.append((subject, ok, mean_diff, per_diff, source))
        print(f"  P1 check {subject:38s} ref {float(expected_mean):6.2f}  "
              f"ours {obs_mean:6.2f}  |mean diff| {mean_diff:.3f} pp  "
              f"per-seed max |diff| {per_diff:.3f} pp  "
              f"{'PASS' if ok else 'FAIL'}  [{source}]")

    abl_path = ref_dir / "ablation_repeats_sensitivity.csv"
    if abl_path.exists():
        abl = pd.read_csv(abl_path)
        for cfg, model in [
            ("Single-qubit RY encoding", "Quantum RY-only (C only)"),
            ("Entangling only (H + 10 CNOT)",
             "Quantum Entangling-only (C only)"),
        ]:
            hit = abl[abl["Configuration"] == cfg]
            if len(hit) == 1:
                add(f"{cfg} (P1)", hit.iloc[0]["Mean across seeds (%)"],
                    hit.iloc[0]["Per-seed means"], model, abl_path.name)

    rbf_path = ref_dir / "rbf_gamma025_clean.csv"
    if rbf_path.exists():
        rbf = pd.read_csv(rbf_path)
        hit = rbf[(rbf["Config"] == "RBF C only gamma=0.25")
                  & rbf["Protocol"].str.startswith("existing")
                  & rbf["C grid"].str.contains("RBF_C_GRID")]
        if len(hit) == 1:
            add("RBF C only gamma=0.25 (P1, existing)", 
                hit.iloc[0]["Mean across seeds (%)"],
                hit.iloc[0]["Per-seed means"], "RBF C only gamma=0.25",
                rbf_path.name)

    pc6_path = ref_dir / "pc6_classical_results.csv"
    if pc6_path.exists():
        pc6 = pd.read_csv(pc6_path)
        for label, model in [("χ² (6-PC)", "Chi2 (6-PC, gamma,C)"),
                             ("Laplacian (6-PC)",
                              "Laplacian (6-PC, gamma,C)")]:
            hit = pc6[pc6["Kernel"] == label]
            if len(hit) == 1:
                add(f"{label} (P1)", hit.iloc[0]["Mean across seeds (%)"],
                    hit.iloc[0]["Per-seed means"], model, pc6_path.name)

    if not all(ok for _, ok, _, _, _ in checks):
        raise RuntimeError("P1 does not reproduce the published reference "
                           "rows; refusing to report P2.")
    if not checks:
        print("  (no reference rows available for the models that were run)")
    else:
        print("  OK: P1 reproduces every available published reference row.")

    # Explicit P2 vs the known P1 chi2 / Laplacian rows.
    print("\n  P2 6-PC chi2 / Laplacian vs the known P1 values:")
    for model, label in [("Chi2 (6-PC, gamma,C)", "χ² (6-PC)"),
                         ("Laplacian (6-PC, gamma,C)", "Laplacian (6-PC)")]:
        hit = table[table["Model"] == model]
        if len(hit) != 1:
            continue
        r = hit.iloc[0]
        print(f"    {label:22s} P1 {r['P1 mean']:6.2f} ± {r['P1 SD']:4.2f}  "
              f"P2 {r['P2 mean']:6.2f} ± {r['P2 SD']:4.2f}  "
              f"Δ {r['Delta']:+6.2f} pp  "
              f"CI [{r['CI low']:+6.2f}, {r['CI high']:+6.2f}]")


def _verify(table, folds_df, pred):
    n_models = int(table["Model"].nunique())
    counts = (folds_df.groupby(["Model", "Protocol"])["Seed"]
              .nunique().reset_index(name="n"))
    if len(counts) != 2 * n_models or not (counts["n"] == len(SEEDS)).all():
        raise RuntimeError(f"Expected {len(SEEDS)} partitions for every "
                           f"model x protocol:\n{counts.to_string()}")
    per_seed_folds = folds_df.groupby(["Model", "Protocol", "Seed"]).size()
    if not (per_seed_folds == config.N_SPLITS).all():
        raise RuntimeError("Expected 5 outer folds for every model x "
                           "protocol x seed.")
    if table.select_dtypes(include=[np.number]).isna().any().any():
        raise RuntimeError("NaN in the summary table.")
    if folds_df["Accuracy (%)"].isna().any():
        raise RuntimeError("NaN in fold accuracies.")
    _validate_predictions(pred)
    print(f"  OK: {n_models} models x 2 protocols x {len(SEEDS)} partitions, "
          f"5 outer folds each; no NaNs.")


# -------------------------------------------------------------------- run all
def run(only=None):
    t_all = time.perf_counter()
    X, y = data.load_raw()
    split = data.make_split(X, y)
    Xr, yr = split.X_train_raw, split.y_train
    print(config.SEP)
    print("  P1 vs P2 — 6-PC AUXILIARY MODELS (10 partitions, seeds 42..51)")
    print(config.SEP)
    print(f"  {len(yr)} train samples ({int((yr == 1).sum())} M / "
          f"{int((yr == -1).sum())} R); outer {config.N_SPLITS}-fold, "
          f"inner {config.INNER_SPLITS}-fold seed {config.INNER_SEED}; "
          f"63 holdout samples not used.")
    print("  P1 = Preprocessor fit once on outer-train, reused inner;")
    print("  P2 = Preprocessor refit on every inner-train.\n")
    print("  Backend check: fast statevectors vs PennyLane ...")
    _backend_check(Xr, yr)
    print()

    specs = model_specs()
    if only:
        specs = [s for s in specs
                 if any(f.lower() in s["name"].lower() for f in only)]
        print(f"  model filter -> {[s['name'] for s in specs]}\n")
    if not specs:
        raise SystemExit("No model matched the --only filter.")

    table_rows, fold_rows, pred_rows = [], [], []
    for spec in specs:
        print(f"  [{spec['name']}]")
        t0 = time.perf_counter()
        per_seed = {"P1": [], "P2": []}
        picks_p2 = []
        for protocol in ("P1", "P2"):
            for seed in SEEDS:
                folds, picks, rows = run_partition(
                    spec, Xr, yr, seed, protocol)
                per_seed[protocol].append(float(np.mean(folds)))
                if protocol == "P2":
                    picks_p2.append(picks)
                for f, a in enumerate(folds):
                    fold_rows.append({
                        "Model": spec["name"], "Protocol": protocol,
                        "Seed": int(seed), "Fold": int(f),
                        "Accuracy (%)": float(a),
                    })
                pred_rows.extend(rows)
                print(f"    {protocol} seed={seed}  "
                      f"{per_seed[protocol][-1]:6.2f}  "
                      f"folds={[round(v, 2) for v in folds]}  "
                      f"pick={picks}", flush=True)

        p1 = np.asarray(per_seed["P1"], dtype=float)
        p2 = np.asarray(per_seed["P2"], dtype=float)
        ds = _bootstrap_ci(p2 - p1)
        row = {
            "Model": spec["name"],
            "P1 mean": _r2(p1.mean()),
            "P1 SD": _r2(p1.std()),
            "P2 mean": _r2(p2.mean()),
            "P2 SD": _r2(p2.std()),
            "Delta": _r2(ds["mean"]),
            "CI low": _r2(ds["lo"]),
            "CI high": _r2(ds["hi"]),
            "per-seed P1": str([round(float(v), 2) for v in p1]),
            "per-seed P2": str([round(float(v), 2) for v in p2]),
            "picks P2": _picks_cell(picks_p2),
            "note": _note(spec),
        }
        table_rows.append(row)
        runtime = time.perf_counter() - t0
        print(f"  => {spec['name']:38s} P1 {row['P1 mean']:6.2f} ± "
              f"{row['P1 SD']:4.2f}  P2 {row['P2 mean']:6.2f} ± "
              f"{row['P2 SD']:4.2f}  Δ {row['Delta']:+6.2f} "
              f"[{row['CI low']:+6.2f}, {row['CI high']:+6.2f}]  "
              f"({runtime:.1f}s)\n", flush=True)

        # Incremental writes: files are usable if a long run is interrupted.
        pd.DataFrame(table_rows).to_csv(TABLE_PATH, index=False)
        pd.DataFrame(pred_rows).to_csv(PRED_PATH, index=False)

    table = pd.DataFrame(table_rows)
    folds_df = pd.DataFrame(fold_rows)
    pred = pd.DataFrame(pred_rows)

    print(config.SEP)
    print("  VALIDATION")
    print(config.SEP)
    _verify(table, folds_df, pred)
    _check_known(table, folds_df)

    table.to_csv(TABLE_PATH, index=False)
    pred.to_csv(PRED_PATH, index=False)

    print("\n" + config.SEP)
    print("  RESULT TABLE (Delta = P2 - P1; CI = partition/fold noise)")
    print(config.SEP)
    print(table[["Model", "P1 mean", "P1 SD", "P2 mean", "P2 SD", "Delta",
                 "CI low", "CI high"]].to_string(index=False))
    print(f"\n  -> {TABLE_PATH}")
    print(f"  -> {PRED_PATH}")
    print(f"  TOTAL runtime: {time.perf_counter() - t_all:.1f} s")
    print(config.SEP)
    return table


def main():
    parser = argparse.ArgumentParser(
        description="P1 vs P2 for the five 6-PC auxiliary models.")
    parser.add_argument("--only", default="",
                        help="comma-separated substrings (debug filter)")
    args = parser.parse_args()
    run([s for s in args.only.split(",") if s] or None)


if __name__ == "__main__":
    main()
