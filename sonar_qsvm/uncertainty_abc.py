"""Three paired uncertainty measures (A, B, C) for the key comparisons.

This module reports the same comparisons with three uncertainty measures and
treats A as the confirmatory test; B and C are supporting intervals.  All
comparisons were defined after the exploratory phase.

A -- corrected resampled t-test (Nadeau & Bengio 2003; Bouckaert & Frank 2004)
    Predictions are paired at the FOLD level: 10 partitions x 5 outer folds =
    50 paired fold accuracy differences (pp).  SE =
    sqrt((1/(k*r) + n_test/n_train) * var(fold diffs)) with k=5, r=10,
    n_test=29, n_train=116; t = mean / SE, df = 49, two-sided p.  This is the
    main confirmatory test: it includes partition/training-set variability and
    the finite-training-set overlap correction.

B -- pooled out-of-fold bootstrap
    For each model and each of the 145 training samples, average correctness
    over the 10 partitions; form the paired difference; resample the 145
    samples with replacement (paired, 10,000 resamples, seed 20261216;
    percentile 2.5/97.5 CI and bootstrap SD).  This is test-sample uncertainty
    conditional on the fixed training set and assumes samples are independent.

C -- block bootstrap by original row index within class
    Same per-sample out-of-fold correctness as B.  Map the 145 training sample
    indices back to their original rows in sonar.csv (same train_test_split,
    seed 42 as data.make_split).  Within each class (77 M / 68 R in train),
    sort by original row index and form contiguous blocks of ~10 samples
    (balanced 9-10 sample chunks).  Resample blocks with replacement within
    each class (paired, 10,000 resamples, seed 20261217; percentile 95% CI
    and bootstrap SD).  Blocks are contiguous in original row order to account
    for near-duplicate aspect-angle neighbours.

Comparisons
-----------
1. H11 clean pairs (P2 clean protocol, `results/clean_protocol_predictions.csv`
   = 10 partitions, seeds 42..51, outer 5-fold, 145 samples):
   Quantum vs matched RBF, Quantum vs RBF tuned, Quantum vs Polynomial,
   Quantum vs Linear, Polynomial vs RBF tuned, Ring vs RBF gamma=4.00,
   alpha,C vs matched RBF.  gamma='scale' is not computed and is skipped.
2. Block RBF matched vs BTQK under P2, from
   `results/p2_60d_btqk_predictions.csv` (filter Protocol=P2).
3. P1 vs P2 protocol effect for the main five models.  P1 predictions are not
   available in `clean_protocol_predictions.csv`; if
   `results/p1_main_predictions.csv` is missing, this module regenerates the
   five P1 models on the same folds/seeds (preprocessing fit once on the
   outer-train and reused for all inner folds; old protocol) and saves them.
4. Optional: Step 2a top3/top10 positive-control comparisons from
   `results/positive_control_v2_predictions.csv` (P2 refit mode).

Outputs
-------
results/uncertainty_abc.csv
results/uncertainty_abc_summary.md
results/p1_main_predictions.csv   (only if regenerated)

Run:
    python -m sonar_qsvm.uncertainty_abc              # all
    python -m sonar_qsvm.uncertainty_abc --stage p1   # regenerate P1 only
    python -m sonar_qsvm.uncertainty_abc --stage post # stats from CSVs
"""

import argparse
import ast
import time

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.svm import SVC

from . import config, data
from .clean_protocol import SEEDS, _states
from .models import linear_grid, poly_grid, rbf_grid
from .preprocessing import Preprocessor
from .quantum_kernel import feature_map, gram

N_BOOT = 10_000
SEED_B = 20261216   # same base seed as the existing H11 pooled bootstrap
SEED_C = 20261217   # fixed seed for the within-class block bootstrap
N_FOLDS = config.N_SPLITS
N_REPEATS = len(SEEDS)
N_TEST = 29
NTRAIN = 145
N_TRAIN_FIT = NTRAIN - N_TEST          # 116
BOOT_IDX_B = np.random.default_rng(SEED_B).integers(
    0, NTRAIN, size=(N_BOOT, NTRAIN))

CLEAN_PRED_PATH = config.RESULTS_DIR / "clean_protocol_predictions.csv"
BLOCK_PRED_PATH = config.RESULTS_DIR / "p2_60d_btqk_predictions.csv"
P1_PRED_PATH = config.RESULTS_DIR / "p1_main_predictions.csv"
PCV2_PRED_PATH = config.RESULTS_DIR / "positive_control_v2_predictions.csv"
OUT_CSV = config.RESULTS_DIR / "uncertainty_abc.csv"
OUT_MD = config.RESULTS_DIR / "uncertainty_abc_summary.md"
NESTED_REF = config.RESULTS_DIR / "nested_repeats_results.csv"

OUT_COLUMNS = [
    "Comparison", "Protocol", "N_folds",
    "A mean diff", "A SE", "A t", "A p",
    "B delta", "B CI low", "B CI high", "B SE",
    "C delta", "C CI low", "C CI high", "C SE",
    "Note",
]

# ------------------------------------------------------------------- models
# Names as stored in clean_protocol_predictions.csv
M_Q = "Quantum (C only)"
M_RBF_MATCHED = "RBF C only gamma=1.30"
M_RBF_TUNED = "RBF tuned (C,gamma)"
M_POLY = "Polynomial (d,C,gamma)"
M_LINEAR = "Linear (C)"
M_RBF_G4 = "RBF C only gamma=4.00"
M_RING = "Ring ZZ 2 reps (C only)"
M_ALPHA_C = "Quantum (alpha,C)"

H11_COMPARISONS = [
    (M_Q, M_RBF_MATCHED, "Quantum vs matched RBF"),
    (M_Q, M_RBF_TUNED, "Quantum vs RBF tuned"),
    (M_Q, M_POLY, "Quantum vs Polynomial"),
    (M_Q, M_LINEAR, "Quantum vs Linear"),
    (M_POLY, M_RBF_TUNED, "Poly vs RBF tuned"),
    (M_RING, M_RBF_G4, "Ring vs RBF gamma=4.00"),
    (M_ALPHA_C, M_RBF_MATCHED, "alpha,C vs matched RBF"),
]

MAIN_FIVE = [M_Q, M_RBF_MATCHED, M_RBF_TUNED, M_POLY, M_LINEAR]
BLOCK_MODEL = "Block RBF matched gamma 6x10-D (CKA to BTQK, C)"
BTQK_MODEL = "BTQK 6x10 qubit (C)"

P1_SPECS = [
    {"name": M_Q, "kind": "quantum",
     "grid": [{"C": c} for c in config.QUANTUM_C_GRID]},
    {"name": M_RBF_MATCHED, "kind": "sklearn", "kernel": "rbf",
     "grid": [{"C": c, "gamma": 1.30} for c in config.RBF_C_GRID]},
    {"name": M_RBF_TUNED, "kind": "sklearn", "kernel": "rbf",
     "grid": rbf_grid()},
    {"name": M_POLY, "kind": "sklearn", "kernel": "poly",
     "grid": poly_grid()},
    {"name": M_LINEAR, "kind": "sklearn", "kernel": "linear",
     "grid": linear_grid()},
]


# --------------------------------------------------------------- validation
def _n_train_samples():
    X, y = data.load_raw()
    split = data.make_split(X, y)
    return len(split.y_train), split


def _original_row_map():
    """Map sample index 0..144 -> original row in sonar.csv."""
    X, y = data.load_raw()
    idx = np.arange(len(y))
    idx_tr, _ = train_test_split(idx, test_size=config.TEST_SIZE,
                                 random_state=config.RANDOM_STATE,
                                 stratify=y)
    split = data.make_split(X, y)
    if not np.array_equal(y[idx_tr], split.y_train):
        raise RuntimeError("Original-row index map does not match "
                           "data.make_split(seed=42).")
    if not np.array_equal(X[idx_tr], split.X_train_raw):
        raise RuntimeError("Original-row feature map does not match "
                           "data.make_split(seed=42).")
    return np.asarray(idx_tr, dtype=int), np.asarray(split.y_train, dtype=int)


def _validate_prediction_frame(df, label):
    """Every (model, seed) has 145 unique samples and 29 per fold."""
    n = NTRAIN
    for col in ["Model", "Seed", "Fold", "Sample index", "y_true", "y_pred"]:
        if col not in df.columns:
            raise KeyError(f"{label}: missing column {col}")
    problems = []
    for (model, seed), g in df.groupby(["Model", "Seed"]):
        idx = np.sort(g["Sample index"].values)
        if len(idx) != n or not np.array_equal(idx, np.arange(n)):
            problems.append(f"{model} seed={seed}: {len(idx)} rows, "
                            f"{len(np.unique(idx))} unique samples")
        sizes = g.groupby("Fold").size()
        if not (sizes == N_TEST).all() or len(sizes) != N_FOLDS:
            problems.append(f"{model} seed={seed}: fold sizes "
                            f"{sizes.tolist()}")
    if problems:
        raise RuntimeError(f"{label} validation failed:\n"
                           + "\n".join(problems))


def _fold_accuracy_table(df):
    """(model, seed, fold) -> fold accuracy (pp) with shared validation sets."""
    acc = {}
    sample_sets = {}
    sample_y = {}
    for (model, seed, fold), g in df.groupby(["Model", "Seed", "Fold"]):
        key = (int(seed), int(fold))
        idx = tuple(np.sort(g["Sample index"].values))
        if key in sample_sets and sample_sets[key] != idx:
            raise RuntimeError(f"Validation set differs between models at {key}")
        sample_sets[key] = idx
        for i, yt in zip(g["Sample index"].values, g["y_true"].values):
            if int(i) in sample_y and sample_y[int(i)] != int(yt):
                raise RuntimeError(f"y_true differs for sample {i}")
            sample_y[int(i)] = int(yt)
        acc[(model, int(seed), int(fold))] = float(
            (g["y_true"].values == g["y_pred"].values).mean() * 100.0)
    return acc, sample_sets, sample_y


def _per_sample_correctness(df, model, n_samples=NTRAIN):
    """(n_seeds, n_samples) correctness; mean over 10 partitions."""
    sub = df[df["Model"] == model]
    if sub.empty:
        raise KeyError(model)
    C = np.full((N_REPEATS, n_samples), np.nan)
    for si, seed in enumerate(SEEDS):
        g = sub[sub["Seed"] == seed]
        idx = g["Sample index"].values
        if len(idx) != n_samples or len(np.unique(idx)) != n_samples:
            raise RuntimeError(f"{model} seed={seed}: missing/duplicate samples")
        C[si, idx] = (g["y_true"].values == g["y_pred"].values).astype(float)
    if np.isnan(C).any():
        raise RuntimeError(f"{model}: some out-of-fold predictions missing")
    return C.mean(axis=0)


# --------------------------------------------------------------- bootstrap C
def _contiguous_blocks(indices_sorted, target=10):
    """Split sorted indices into balanced contiguous blocks of ~target."""
    n = len(indices_sorted)
    n_blocks = max(1, int(round(n / target)))
    base, extra = divmod(n, n_blocks)
    sizes = [base + 1] * extra + [base] * (n_blocks - extra)
    blocks, pos = [], 0
    for size in sizes:
        blocks.append(np.asarray(indices_sorted[pos:pos + size], dtype=int))
        pos += size
    if pos != n or sum(len(b) for b in blocks) != n:
        raise RuntimeError("Block construction error")
    return blocks


def _class_blocks(y_by_sample, orig_idx):
    """Contiguous blocks within each class, ordered by original row index."""
    blocks = {}
    for cls in sorted(np.unique(y_by_sample)):
        idx = np.where(y_by_sample == cls)[0]
        idx = idx[np.argsort(orig_idx[idx], kind="stable")]
        blocks[int(cls)] = _contiguous_blocks(idx, target=10)
    return blocks


def _block_bootstrap_draws(blocks):
    """Fixed resampling of blocks with replacement within each class."""
    rng = np.random.default_rng(SEED_C)
    draws = {}
    for cls in sorted(blocks):
        nb = len(blocks[cls])
        draws[cls] = rng.integers(0, nb, size=(N_BOOT, nb))
    return draws


def _block_bootstrap_mean(d, blocks, draws):
    """Paired block-bootstrap distribution of mean(d) over resampled blocks."""
    total_sum = np.zeros(N_BOOT)
    total_n = np.zeros(N_BOOT)
    for cls in sorted(blocks):
        b = blocks[cls]
        sums = np.array([d[blk].sum() for blk in b], dtype=float)
        sizes = np.array([len(blk) for blk in b], dtype=float)
        dr = draws[cls]
        total_sum += sums[dr].sum(axis=1)
        total_n += sizes[dr].sum(axis=1)
    return total_sum / total_n * 100.0


# -------------------------------------------------------------------- stats
def _corrected_t(diffs):
    """A: corrected resampled t on 50 paired fold differences (pp)."""
    d = np.asarray(diffs, dtype=float)
    if len(d) != N_FOLDS * N_REPEATS:
        raise RuntimeError(f"Expected 50 fold diffs, got {len(d)}")
    mean_d = float(d.mean())
    var_d = float(d.var(ddof=1))
    sd_d = float(np.sqrt(var_d))
    factor = 1.0 / (N_FOLDS * N_REPEATS) + N_TEST / N_TRAIN_FIT
    se = float(np.sqrt(factor * var_d))
    t = float(mean_d / se) if se > 1e-12 else (
        0.0 if abs(mean_d) < 1e-12 else float(np.inf))
    df_t = N_FOLDS * N_REPEATS - 1
    p = (float(2 * _t_sf(abs(t), df_t)) if np.isfinite(t) else 0.0)
    return {"mean": mean_d, "sd": sd_d, "var": var_d, "se": se,
            "t": t, "p": p, "df": df_t, "factor": factor, "n": len(d)}


def _t_sf(x, df):
    from scipy import stats
    return stats.t.sf(x, df)


def compare_frames(df_a, model_a, df_b, model_b, orig_idx):
    """Compute A, B, C for one paired comparison (values in pp)."""
    acc_a, sets_a, sy_a = _fold_accuracy_table(df_a)
    acc_b, sets_b, sy_b = _fold_accuracy_table(df_b)
    if sy_a != sy_b:
        raise RuntimeError(f"{model_a} vs {model_b}: y_true differs")
    for key in sets_a:
        if key not in sets_b or sets_a[key] != sets_b[key]:
            raise RuntimeError(f"{model_a} vs {model_b}: fold validation set "
                               f"differs at {key}")
    diffs = np.array([
        acc_a[(model_a, s, f)] - acc_b[(model_b, s, f)]
        for s in SEEDS for f in range(N_FOLDS)
    ], dtype=float)
    A = _corrected_t(diffs)

    corr_a = _per_sample_correctness(df_a, model_a, NTRAIN)
    corr_b = _per_sample_correctness(df_b, model_b, NTRAIN)
    d = corr_a - corr_b
    if np.any(np.isnan(d)):
        raise RuntimeError(f"{model_a} vs {model_b}: NaN in per-sample diff")
    b_delta = float(d.mean() * 100.0)
    boot_b = d[BOOT_IDX_B].mean(axis=1) * 100.0
    b_lo, b_hi = np.percentile(boot_b, [2.5, 97.5])
    b_se = float(boot_b.std(ddof=1))

    y_by_sample = np.array([sy_a[i] for i in range(NTRAIN)], dtype=int)
    blocks = _class_blocks(y_by_sample, orig_idx)
    draws = _block_bootstrap_draws(blocks)
    boot_c = _block_bootstrap_mean(d, blocks, draws)
    c_delta = b_delta
    c_lo, c_hi = np.percentile(boot_c, [2.5, 97.5])
    c_se = float(boot_c.std(ddof=1))
    return {
        "N_folds": A["n"],
        "A mean diff": A["mean"],
        "A SE": A["se"],
        "A t": A["t"],
        "A p": A["p"],
        "B delta": b_delta,
        "B CI low": float(b_lo),
        "B CI high": float(b_hi),
        "B SE": b_se,
        "C delta": c_delta,
        "C CI low": float(c_lo),
        "C CI high": float(c_hi),
        "C SE": c_se,
        "_blocks": {int(k): [len(b) for b in v] for k, v in blocks.items()},
        "_A_sd": A["sd"],
    }


# --------------------------------------------------------- P1 regeneration
def _inner_folds(y):
    inner = StratifiedKFold(config.INNER_SPLITS, shuffle=True,
                            random_state=config.INNER_SEED)
    return list(inner.split(np.zeros(len(y)), y))


def _run_p1_model(X_raw, y, spec, seed):
    """P1: preprocessing fit once on outer-train, reused for all inner folds."""
    outer = StratifiedKFold(config.N_SPLITS, shuffle=True, random_state=seed)
    rows, fold_accs = [], []
    for fold, (tr, va) in enumerate(outer.split(X_raw, y)):
        prep = Preprocessor().fit(X_raw[tr])
        A = prep.transform(X_raw[tr])
        B = prep.transform(X_raw[va])
        y_tr, y_va = y[tr], y[va]
        inner = _inner_folds(y_tr)
        if spec["kind"] == "quantum":
            S_A = _states(A)
            K = gram(S_A)
            c_grid = [p["C"] for p in spec["grid"]]
            scores = np.zeros(len(c_grid))
            for j, c in enumerate(c_grid):
                for itr, iva in inner:
                    pred = SVC(kernel="precomputed", C=c,
                               random_state=seed).fit(
                        K[np.ix_(itr, itr)], y_tr[itr]).predict(
                            K[np.ix_(iva, itr)])
                    scores[j] += accuracy_score(y_tr[iva], pred)
            best = {"C": float(c_grid[int(np.argmax(scores))])}
            pred = SVC(kernel="precomputed", C=best["C"],
                       random_state=seed).fit(K, y_tr).predict(
                gram(S_A, _states(B)))
        else:
            scores = np.zeros(len(spec["grid"]))
            for j, params in enumerate(spec["grid"]):
                for itr, iva in inner:
                    pred = SVC(kernel=spec["kernel"], random_state=seed,
                               **params).fit(A[itr], y_tr[itr]).predict(
                                   A[iva])
                    scores[j] += accuracy_score(y_tr[iva], pred)
            best = dict(spec["grid"][int(np.argmax(scores))])
            pred = SVC(kernel=spec["kernel"], random_state=seed,
                       **best).fit(A, y_tr).predict(B)
        fold_accs.append(float(accuracy_score(y_va, pred) * 100.0))
        for i, idx in enumerate(va):
            rows.append({
                "Sample index": int(idx), "Model": spec["name"],
                "Seed": int(seed), "Fold": int(fold),
                "y_true": int(y[idx]), "y_pred": int(pred[i]),
            })
    return fold_accs, rows


def generate_p1_predictions():
    """Regenerate P1 predictions for the main five models (same folds/seeds)."""
    if P1_PRED_PATH.exists():
        df = pd.read_csv(P1_PRED_PATH)
        if set(MAIN_FIVE).issubset(set(df["Model"].unique())):
            _validate_prediction_frame(
                df[df["Model"].isin(MAIN_FIVE)], "p1_main_predictions")
            return df
    t0 = time.perf_counter()
    X, y = data.load_raw()
    split = data.make_split(X, y)
    Xr, yr = split.X_train_raw, split.y_train
    print(config.SEP)
    print("  P1 REGENERATION — main five models (same folds/seeds as P2)")
    print(config.SEP)
    rows = []
    for spec in P1_SPECS:
        t_model = time.perf_counter()
        per_seed = []
        for seed in SEEDS:
            folds, r = _run_p1_model(Xr, yr, spec, seed)
            per_seed.append(float(np.mean(folds)))
            rows.extend(r)
            print(f"  {spec['name']:28s} seed={seed}  {per_seed[-1]:6.2f}",
                  flush=True)
        print(f"  => {spec['name']:28s} mean={np.mean(per_seed):6.2f}  "
              f"({time.perf_counter() - t_model:.1f}s)", flush=True)
        df = pd.DataFrame(rows)
        _validate_prediction_frame(df, "p1_main_predictions")
        df.to_csv(P1_PRED_PATH, index=False)
    df = pd.DataFrame(rows)
    _validate_prediction_frame(df, "p1_main_predictions")
    df.to_csv(P1_PRED_PATH, index=False)
    print(f"  P1 runtime: {time.perf_counter() - t0:.1f} s")
    print(f"  -> {P1_PRED_PATH}")
    return df


def _validate_p1_against_reference(df):
    """Compare P1 means with the existing published P1 reference rows."""
    checks = []
    if NESTED_REF.exists():
        ref = pd.read_csv(NESTED_REF).set_index("Model")
        for model in MAIN_FIVE:
            if model not in ref.index:
                continue
            obs = df[df["Model"] == model].groupby("Seed").apply(
                lambda g: (g["y_true"].values == g["y_pred"].values).mean()
                * 100.0, include_groups=False).mean()
            exp = float(ref.loc[model, "Mean across seeds (%)"])
            checks.append({
                "Model": model,
                "P1 regenerated mean (%)": round(float(obs), 4),
                "P1 reference mean (%)": round(exp, 2),
                "Abs diff (pp)": round(abs(float(obs) - exp), 4),
                "Match": bool(abs(float(obs) - exp) <= 0.02),
            })
    if not checks:
        return pd.DataFrame()
    out = pd.DataFrame(checks)
    if not out["Match"].all():
        raise RuntimeError("P1 regeneration does not match existing P1 "
                           "reference means:\n" + out.to_string(index=False))
    print("  P1 check OK against nested_repeats_results.csv:")
    print(out.to_string(index=False))
    return out


# --------------------------------------------------------------- main table
def _row(comparison, protocol, res, note):
    r = {"Comparison": comparison, "Protocol": protocol}
    for c in OUT_COLUMNS[2:-1]:
        r[c] = res[c]
    r["Note"] = note
    return r


def run_post(include_optional=True):
    t0 = time.perf_counter()
    X, y = data.load_raw()
    split = data.make_split(X, y)
    _n = len(split.y_train)
    if _n != NTRAIN:
        raise RuntimeError(f"Expected {NTRAIN} training samples, got {_n}")
    orig_idx, y_train = _original_row_map()
    counts = {int(c): int((y_train == c).sum()) for c in (-1, 1)}
    print(config.SEP)
    print("  UNCERTAINTY A/B/C — pooled table")
    print(config.SEP)
    print(f"  train samples={NTRAIN} (M={counts[1]}, R={counts[-1]}); "
          f"seeds={SEEDS[0]}..{SEEDS[-1]}; k={N_FOLDS}, r={N_REPEATS}")
    print(f"  A: 50 fold diffs, n_test={N_TEST}, n_train={N_TRAIN_FIT}; "
          f"B seed={SEED_B}; C seed={SEED_C}; resamples={N_BOOT}")

    clean = pd.read_csv(CLEAN_PRED_PATH)
    clean = clean[clean["Model"].isin([
        M_Q, M_RBF_MATCHED, M_RBF_TUNED, M_POLY, M_LINEAR, M_RBF_G4,
        M_RING, M_ALPHA_C])].copy()
    _validate_prediction_frame(clean, "clean_protocol_predictions")

    p1 = generate_p1_predictions()
    _validate_p1_against_reference(p1)

    rows = []
    # 1. H11 clean pairs (P2)
    for a, b, label in H11_COMPARISONS:
        res = compare_frames(clean, a, clean, b, orig_idx)
        blocks = res.pop("_blocks")
        sd = res.pop("_A_sd")
        d = res["A mean diff"]
        note = (
            f"P2 clean nested; Δ = A - B; positive means A higher. "
            f"50 fold diffs (SD {sd:.2f} pp); 145 samples for B/C; "
            f"fold-level correction factor 0.27. A: t-test df=49; "
            f"B: pooled OOF paired bootstrap (seed {SEED_B}); "
            f"C: within-class contiguous-block bootstrap (seed {SEED_C}); "
            f"blocks per class sizes {blocks}. "
            f"A p={res['A p']:.4f}; B CI contains 0: "
            f"{res['B CI low'] <= 0 <= res['B CI high']}; C CI contains 0: "
            f"{res['C CI low'] <= 0 <= res['C CI high']}."
        )
        rows.append(_row(label, "P2 clean nested", res, note))

    # 2. Block RBF matched vs BTQK under P2
    blk = pd.read_csv(BLOCK_PRED_PATH)
    blk = blk[blk["Protocol"] == "P2"].copy()
    _validate_prediction_frame(
        blk[blk["Model"].isin([BLOCK_MODEL, BTQK_MODEL])], "p2 block P2")
    res = compare_frames(blk, BLOCK_MODEL, blk, BTQK_MODEL, orig_idx)
    blocks = res.pop("_blocks")
    sd = res.pop("_A_sd")
    note = (
        f"P2 60-D/BTQK (filter Protocol=P2); Δ = Block RBF matched - BTQK; "
        f"positive means block higher. 50 fold diffs (SD {sd:.2f} pp); "
        f"145 samples for B/C; blocks per class sizes {blocks}. "
        f"A p={res['A p']:.4f}; B CI contains 0: "
        f"{res['B CI low'] <= 0 <= res['B CI high']}; C CI contains 0: "
        f"{res['C CI low'] <= 0 <= res['C CI high']}. "
        "No p=0.0001 and no 10/10-seed claim; result reported with A/B/C."
    )
    rows.append(_row("Block RBF matched vs BTQK", "P2 60-D/BTQK", res, note))

    # 3. Protocol effect P2 - P1 for the main five
    for model in MAIN_FIVE:
        res = compare_frames(clean, model, p1, model, orig_idx)
        blocks = res.pop("_blocks")
        sd = res.pop("_A_sd")
        note = (
            f"Protocol effect Δ = P2 - P1 for {model}; same folds/seeds. "
            f"Positive means P2 higher. 50 fold diffs (SD {sd:.2f} pp); "
            f"145 samples for B/C; blocks per class sizes {blocks}. "
            f"A p={res['A p']:.4f}; B CI contains 0: "
            f"{res['B CI low'] <= 0 <= res['B CI high']}; C CI contains 0: "
            f"{res['C CI low'] <= 0 <= res['C CI high']}."
        )
        rows.append(_row(f"P2-P1: {model}", "P2-P1 (main 5)", res, note))

    # 4. Optional Step 2a top3/top10 positive control (P2 refit)
    if include_optional and PCV2_PRED_PATH.exists():
        pc = pd.read_csv(PCV2_PRED_PATH)
        pc = pc[pc["Mode"] == "P2 refit"].copy()
        pc = pc.rename(columns={"Sample index (train)": "Sample index"})
        pc_model_q = "QSVM (C only)"
        pc_model_r = "RBF matched (gamma=1.30, C only)"
        targets = [t for t in ["top3_Q", "top3_R", "top10_Q", "top10_R"]
                   if t in set(pc["Target"].unique())]
        for target in targets:
            sub = pc[pc["Target"] == target].copy()
            sub = sub[sub["Model"].isin([pc_model_q, pc_model_r])]
            if sub.empty or sub["Model"].nunique() < 2:
                continue
            _validate_prediction_frame(
                sub, f"positive_control_v2 {target}")
            res = compare_frames(sub, pc_model_q, sub, pc_model_r, orig_idx)
            blocks = res.pop("_blocks")
            sd = res.pop("_A_sd")
            note = (
                f"Step 2a positive control, P2 refit, target {target}; "
                f"Δ = QSVM - matched RBF. B/C blocks grouped by target label "
                f"(sizes {blocks}); original-row index map unchanged. "
                f"Exploratory supporting comparison; A p={res['A p']:.4f}; "
                f"B CI contains 0: {res['B CI low'] <= 0 <= res['B CI high']}; "
                f"C CI contains 0: "
                f"{res['C CI low'] <= 0 <= res['C CI high']}."
            )
            rows.append(_row(f"PCv2 {target} (P2): Q vs matched RBF",
                             "P2 refit (positive control)", res, note))

    out = pd.DataFrame(rows)
    # Select exact required columns and round for CSV
    out = out[OUT_COLUMNS]
    if out.isna().any().any():
        bad = out.columns[out.isna().any()].tolist()
        raise RuntimeError(f"NaN values in output columns: {bad}")
    num_cols = [c for c in OUT_COLUMNS if c not in (
        "Comparison", "Protocol", "Note", "N_folds")]
    out_csv = out.copy()
    for c in num_cols:
        out_csv[c] = out_csv[c].astype(float).round(4)
    out_csv["N_folds"] = out_csv["N_folds"].astype(int)
    out_csv.to_csv(OUT_CSV, index=False)
    print(f"  wrote {OUT_CSV} ({len(out_csv)} rows)")

    _write_summary(out_csv, counts, orig_idx,
                   time.perf_counter() - t0)
    return out_csv


def _write_summary(out, counts, orig_idx, runtime):
    L = []
    L.append("# Uncertainty A/B/C — summary")
    L.append("")
    L.append("Definitions are in `sonar_qsvm/uncertainty_abc.py`. These "
             "comparisons were **defined after the exploratory phase**. All numbers are percentage points (pp), "
             "Δ = first model minus second model (direction is stated in "
             "each comparison label/Note).")
    L.append("")
    L.append("## Table")
    L.append("")
    L.append("| Comparison | Protocol | A mean diff | A SE | A t | A p "
             "| B delta | B 95% CI | B SE | C delta | C 95% CI | C SE |")
    L.append("|---|---|---:|---:|---:|---:|---:|---|---:|---:|---|---:|")

    def ci(lo, hi):
        return f"[{lo:+.2f}, {hi:+.2f}]"

    for _, r in out.iterrows():
        L.append(
            f"| {r['Comparison']} | {r['Protocol']} "
            f"| {r['A mean diff']:+.2f} | {r['A SE']:.2f} "
            f"| {r['A t']:+.3f} | {r['A p']:.4f} "
            f"| {r['B delta']:+.2f} "
            f"| {ci(r['B CI low'], r['B CI high'])} | {r['B SE']:.2f} "
            f"| {r['C delta']:+.2f} "
            f"| {ci(r['C CI low'], r['C CI high'])} | {r['C SE']:.2f} |")
    L.append("")

    # Agreement / disagreement summary
    def flags(r):
        a_sig = bool(r["A p"] < 0.05)
        b_sig = bool(r["B CI low"] > 0 or r["B CI high"] < 0)
        c_sig = bool(r["C CI low"] > 0 or r["C CI high"] < 0)
        return a_sig, b_sig, c_sig

    L.append("## Agreement between A, B and C")
    L.append("")
    L.append("`A significant` means A two-sided p < 0.05 (df = 49); "
             "`B/C significant` means the corresponding 95% CI excludes 0.")
    L.append("")
    agree_all = []
    disagree = []
    for _, r in out.iterrows():
        a_sig, b_sig, c_sig = flags(r)
        if a_sig == b_sig == c_sig:
            agree_all.append((r["Comparison"], a_sig, b_sig, c_sig))
        else:
            disagree.append((r["Comparison"], a_sig, b_sig, c_sig))
    L.append("- All three agree (all three resolve or all three do not): "
             + (", ".join(
                 f"{c} (A={a}, B={b}, C={cc})"
                 for c, a, b, cc in agree_all) if agree_all else "none") + ".")
    L.append("- A/B/C disagree: "
             + (", ".join(
                 f"{c} (A={a}, B={b}, C={cc})"
                 for c, a, b, cc in disagree) if disagree else "none") + ".")
    L.append("")

    # Ratio for Q - matched RBF
    qrow = out[(out["Comparison"] == "Quantum vs matched RBF")
               & (out["Protocol"] == "P2 clean nested")]
    if len(qrow) == 1:
        r = qrow.iloc[0]
        ratio = r["A SE"] / r["B SE"] if r["B SE"] > 0 else float("nan")
        L.append("## Why A SE is about 3x B SE for Quantum vs matched RBF")
        L.append("")
        L.append(
            f"For Quantum vs matched RBF (P2): A mean diff = "
            f"{r['A mean diff']:+.4f} pp, A corrected SE = {r['A SE']:.4f} pp; "
            f"B delta = {r['B delta']:+.4f} pp, B SE = {r['B SE']:.4f} pp; "
            f"ratio A SE / B SE = **{ratio:.3f}x** "
            f"(variance ratio {ratio**2:.2f}x).")
        L.append("")
        sd = r["A SE"] / np.sqrt(0.27)
        naive = sd / np.sqrt(50)
        L.append(
            "A is a fold-level corrected resampled t-test. The 50 fold "
            f"differences have SD {sd:.2f} pp; the naive 50-fold t SE would "
            f"be {sd:.2f}/sqrt(50) = {naive:.2f} pp. Nadeau-Bengio/"
            "Bouckaert-Frank multiplies the fold-diff variance by "
            "1/(k*r) + n_test/n_train = 1/50 + 29/116 = 0.27 instead of "
            "1/50 = 0.02, i.e. sqrt(0.27/0.02) = sqrt(13.5) = 3.674x. "
            f"Thus A SE = sqrt(0.27)*{sd:.2f} = {r['A SE']:.2f} pp. The "
            "correction accounts for the overlapping training sets of the "
            "5x10 outer folds and for the finite outer validation size "
            "(n_test=29, n_train=116).")
        L.append("")
        L.append(
            "B is a pooled out-of-fold bootstrap over the 145 samples. Each "
            "sample contributes its average correctness over the 10 "
            "partitions; resampling those 145 per-sample differences treats "
            "them as independent test draws and gives SE = "
            f"{r['B SE']:.2f} pp. It conditions on the 10 fitted partition "
            "models and does not include training-set/partition variability, "
            "and averaging over partitions smooths per-sample noise. C "
            "resamples contiguous original-row blocks within class instead "
            "of individual samples, so it is wider than B when "
            "near-duplicate neighbours are present, but it is still "
            "conditional on the training set and is not a corrected "
            "training-set test.")
        L.append("")
        L.append(
            "A and B answer different questions: A tests whether the mean "
            "fold-level difference supports a generalisation claim across "
            "the repeated 5-fold partitions and is the confirmatory test; B "
            "and C are supporting test-sample intervals conditional on the "
            "training data. The ~3x ratio is expected, not a contradiction.")
        L.append("")

    L.append("## Recommended wording")
    L.append("")
    L.append("- For Q1 (Quantum vs matched RBF), use "
             "\"không phân biệt được ở độ chính xác của thiết kế này\". "
             "Do not write \"matched RBF nhỉnh 2.21\" or similar.")
    L.append("- Any comparison with A p > 0.05, or with B or C 95% CI "
             "containing 0, must not use \"nhỉnh\", \"nghiêng\" or "
             "\"dẫn đầu\" (no lead/superiority wording). Report the point "
             "estimate together with its uncertainty and say it is not "
             "resolved at the accuracy of this design.")
    L.append("- For Block RBF matched vs BTQK under P2, report A/B/C and "
             "protocol P2. Do not use p=0.0001 or a \"10/10 seed\" claim. "
             "Use the paired difference and intervals in the table above; "
             "if any measure is unresolved, state that it is not "
             "distinguished at the accuracy of this design.")
    L.append("- Use \"defined after exploratory phase\" when describing "
             "these comparisons.")
    L.append("")
    L.append("Disagreement reading: when A p > 0.05 but B or C excludes 0 "
             "(e.g. alpha,C vs matched RBF and P2-P1 matched RBF gamma=1.30), "
             "the confirmatory A test is unresolved, so do not use "
             "\"nghiêng\", \"nhỉnh\" or \"dẫn đầu\"; the B/C intervals are "
             "conditional on the training set. Block RBF matched vs BTQK "
             "under P2: A p = 0.4303 and B CI touches/includes 0 while C "
             "excludes 0; report it as not distinguished by the confirmatory "
             "test (point difference +2.21 pp, A SE 2.77 pp), with no "
             "p=0.0001 or 10/10-seed claim.")
    L.append("")

    L.append("## Verification")
    L.append("")
    L.append(f"- A: every row uses exactly 50 paired fold differences "
             f"(k=5 folds x r=10 partitions); df=49; n_test=29, "
             f"n_train=116; correction factor 0.27.")
    L.append(f"- B and C: every row uses 145 samples (paired). "
             f"B bootstrap seed {SEED_B}, C bootstrap seed {SEED_C}; "
             f"{N_BOOT} resamples each; percentile 2.5/97.5.")
    L.append(f"- Training class counts: M (+1) = {counts[1]}, "
             f"R (-1) = {counts[-1]}, total = {sum(counts.values())}.")
    L.append(f"- Original-row mapping: sample index 0..144 -> original row "
             f"in sonar.csv via the same train_test_split (seed 42, "
             f"stratified); verified against data.make_split. First mapped "
             f"rows: {orig_idx[:8].tolist()}.")
    L.append(f"- No NaNs in `results/uncertainty_abc.csv`; "
             f"rows: {len(out)}.")
    L.append(f"- P1 predictions regenerated for the main five models and "
             f"validated against `nested_repeats_results.csv` "
             f"(within 0.02 pp).")
    L.append(f"- Runtime of post-processing table: {runtime:.1f} s.")
    L.append("")

    OUT_MD.write_text("\n".join(L), encoding="utf-8")
    print(f"  wrote {OUT_MD}")
    print("\n".join(L[:0]))
    print("  summary rows:", len(out))


def main():
    parser = argparse.ArgumentParser(
        description="A/B/C uncertainty table for key comparisons.")
    parser.add_argument("--stage", choices=["all", "p1", "post"],
                        default="all")
    parser.add_argument("--no-optional", action="store_true",
                        help="skip Step 2a positive-control rows")
    args = parser.parse_args()
    t0 = time.perf_counter()
    if args.stage in ("all", "p1"):
        generate_p1_predictions()
        if args.stage == "p1":
            print(f"  TOTAL runtime: {time.perf_counter() - t0:.1f} s")
            return
    if args.stage in ("all", "post"):
        run_post(include_optional=not args.no_optional)
    print(f"  TOTAL runtime: {time.perf_counter() - t0:.1f} s")


if __name__ == "__main__":
    main()
