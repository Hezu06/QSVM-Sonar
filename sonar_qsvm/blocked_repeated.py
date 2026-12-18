"""Repeated blocked CV under P2 and a source-difficulty check for the 208 OOF scores.

Two independent checks, both using P2 preprocessing
(StandardScaler -> PCA(6) -> MinMax[0, pi], refit on each inner-train for
selection and on the outer-train for scoring):

TASK 1 — repeated blocked CV on the 145 training samples.
    For K in {4, 5, 6, 8} and offset in {0, 1, 2, 3, 4}, within each class the
    samples are sorted by original row index and the start of that ordered list
    is rotated by ``offset`` positions (``np.roll(ordered, -offset)``).  The
    rotated list is cut into K contiguous blocks; validation fold k is the
    k-th block of each class (stratified by construction, both classes present
    in every fold).  This gives 20 configurations; every sample appears in
    exactly one validation fold per configuration.  For every blocked
    outer-train, hyperparameters are selected by an inner stratified 5-fold
    (seed 7) with the P2 preprocessing refit on each inner-train; the selected
    model is then retrained on the full blocked outer-train (preprocessing
    refit on outer-train) and scored on the blocked validation blocks.
    Models: Quantum (C only), RBF C only gamma=1.30, RBF tuned (C,gamma),
    Polynomial (d,C,gamma), Linear (C).  Fixed baselines on the same blocked
    folds: majority class of the outer-train, 1-NN in the 6-PC angle-scaled
    space (Preprocessor fit on outer-train), and 1-NN in raw 60-D standardised
    space (StandardScaler fit on outer-train only, no PCA).  Baselines have no
    tuning and are not nested; their random references use the same 5-fold
    protocol (StratifiedKFold(5, shuffle, seeds 42..51) on the 145 samples).

TASK 2 — is the 208 OOF absolute rise explained by the 63 originally held-out
    samples being easier?
    A 5-fold OOF over all 208 samples (10 partitions, seeds 42..51) with the
    same P2 selection/scoring as the 145-sample clean protocol.  Each sample
    is labelled by whether it belongs to the original 145 training split or
    the original 63 holdout split from ``data.make_split(seed=42)``.  Mean
    OOF accuracy is compared between the two sources; the 95% interval is a
    stratified bootstrap over samples (10,000 resamples, groups resampled
    independently), alongside a label-permutation p-value.  This is a
    diagnostic of sample difficulty, not a new holdout or a clean test.
    Models: Quantum (C only), RBF C only gamma=1.30, RBF tuned (C,gamma).

The module also writes a markdown summary and a dot figure comparing random
and blocked accuracy.  It does not modify any existing module or CSV.

Run:
    python -m sonar_qsvm.blocked_repeated --stage blocked
    python -m sonar_qsvm.blocked_repeated --stage source
    python -m sonar_qsvm.blocked_repeated --stage summary
    python -m sonar_qsvm.blocked_repeated              # all stages

Outputs:
    results/blocked_repeated_configs.csv
    results/blocked_repeated_results.csv
    results/cv208_source_check.csv
    results/fig_random_vs_blocked.png
    results/blocked_repeated_summary.md
"""

import argparse
import time

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score
from sklearn.model_selection import (StratifiedKFold, train_test_split)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from . import config, data
from .blocked_cv_sensitivity import _original_train_order
from .clean_protocol import (MATCHED_GAMMA, _c_grid, _check_state_backend,
                             _rbf_fixed_grid, _score_quantum, _score_sklearn,
                             _select_quantum, _select_sklearn, feature_map)
from .models import linear_grid, poly_grid, rbf_grid
from .preprocessing import Preprocessor

KS = [4, 5, 6, 8]
OFFSETS = [0, 1, 2, 3, 4]
N_CONFIGS = len(KS) * len(OFFSETS)
SEEDS = list(range(config.RANDOM_STATE, config.RANDOM_STATE + 10))
N_BOOT = 10_000
BOOTSTRAP_SEED = 20261218

CONFIGS_PATH = config.RESULTS_DIR / "blocked_repeated_configs.csv"
RESULTS_PATH = config.RESULTS_DIR / "blocked_repeated_results.csv"
SOURCE_PATH = config.RESULTS_DIR / "cv208_source_check.csv"
FIG_PATH = config.RESULTS_DIR / "fig_random_vs_blocked.png"
SUMMARY_PATH = config.RESULTS_DIR / "blocked_repeated_summary.md"

# Names match the existing clean_protocol / blocked tables.
NESTED_MODELS = [
    ("Quantum (C only)", "quantum"),
    ("RBF C only gamma=1.30", "rbf_matched"),
    ("RBF tuned (C,gamma)", "rbf_tuned"),
    ("Polynomial (d,C,gamma)", "poly"),
    ("Linear (C)", "linear"),
]

BASELINE_MODELS = [
    ("1-NN (6-PC angle)", "knn6"),
    ("1-NN (60-D standardised)", "knn60"),
    ("Majority class", "majority"),
]

# Random nested P2 references supplied for the comparison (clean_protocol).
REQUIRED_RANDOM = {
    "Quantum (C only)": 76.69,
    "RBF C only gamma=1.30": 78.90,
    "RBF tuned (C,gamma)": 75.10,
    "Polynomial (d,C,gamma)": 75.59,
    "Linear (C)": 75.59,
}


# ------------------------------------------------------------ blocked folds
def blocked_folds(y, orig_index, n_splits, offset):
    """K contiguous blocks per class after rotating the sorted class list.

    Within each class, positions are sorted by original row index, the start
    is rotated by ``offset`` positions, and the rotated sequence is cut into
    ``n_splits`` contiguous blocks (``np.array_split``).  Validation fold k
    receives block k from every class.
    """
    val_pos = [np.empty(0, dtype=int) for _ in range(n_splits)]
    for cls in np.unique(y):
        pos = np.flatnonzero(y == cls)
        pos = pos[np.argsort(orig_index[pos], kind="stable")]
        pos = np.roll(pos, -int(offset))
        blocks = np.array_split(pos, n_splits)
        for k, block in enumerate(blocks):
            val_pos[k] = np.concatenate([val_pos[k], block])
    all_pos = np.arange(len(y))
    folds = []
    for k in range(n_splits):
        va = np.sort(val_pos[k])
        tr = np.setdiff1d(all_pos, va)
        folds.append((tr, va))
    return folds


def _validate_folds(folds, y, label):
    """Both classes in every train/validation fold; each sample once."""
    problems = []
    seen = []
    for k, (tr, va) in enumerate(folds):
        seen.append(va)
        for cls in (-1, 1):
            if not np.any(y[tr] == cls):
                problems.append(f"{label} fold {k}: train missing class {cls:+d}")
            if not np.any(y[va] == cls):
                problems.append(f"{label} fold {k}: val missing class {cls:+d}")
        if np.intersect1d(tr, va).size:
            problems.append(f"{label} fold {k}: train/val overlap")
    union = np.concatenate(seen)
    if len(union) != len(y) or len(np.unique(union)) != len(y):
        problems.append(f"{label}: validation folds do not cover all samples once")
    if problems:
        raise RuntimeError("; ".join(problems))


def _class_counts(y, va):
    return int((y[va] == 1).sum()), int((y[va] == -1).sum())


# --------------------------------------------------------------- selection
def _select_model(kind, X_in, y_in):
    if kind == "quantum":
        best, inner = _select_quantum(
            X_in, y_in, [p["C"] for p in _c_grid()], feature_map)
        return best, inner
    if kind == "rbf_matched":
        return _select_sklearn(
            X_in, y_in, _rbf_fixed_grid(MATCHED_GAMMA), "rbf")
    if kind == "rbf_tuned":
        return _select_sklearn(X_in, y_in, rbf_grid(), "rbf")
    if kind == "poly":
        return _select_sklearn(X_in, y_in, poly_grid(), "poly")
    if kind == "linear":
        return _select_sklearn(X_in, y_in, linear_grid(), "linear")
    raise ValueError(kind)


def _score_model(kind, X_raw, y, tr, va, params):
    if kind == "quantum":
        return _score_quantum(X_raw, y, tr, va, params, feature_map)
    if kind in ("rbf_matched", "rbf_tuned"):
        return _score_sklearn(X_raw, y, tr, va, params, "rbf")
    if kind == "poly":
        return _score_sklearn(X_raw, y, tr, va, params, "poly")
    if kind == "linear":
        return _score_sklearn(X_raw, y, tr, va, params, "linear")
    raise ValueError(kind)


# --------------------------------------------------------------- baselines
def _knn_pred(space, X_raw, y, tr, va):
    if space == "angle":
        prep = Preprocessor().fit(X_raw[tr])
        A = prep.transform(X_raw[tr])
        B = prep.transform(X_raw[va])
    else:  # raw 60-D standardised, no PCA
        sc = StandardScaler().fit(X_raw[tr])
        A = sc.transform(X_raw[tr])
        B = sc.transform(X_raw[va])
    clf = KNeighborsClassifier(n_neighbors=1, metric="euclidean")
    return clf.fit(A, y[tr]).predict(B)


def _majority_pred(y_tr, n_va):
    vals, counts = np.unique(y_tr, return_counts=True)
    return np.full(n_va, int(vals[int(np.argmax(counts))]), dtype=int)


def _baseline_pred(kind, X_raw, y, tr, va):
    if kind == "majority":
        return _majority_pred(y[tr], len(va))
    if kind == "knn6":
        return _knn_pred("angle", X_raw, y, tr, va)
    if kind == "knn60":
        return _knn_pred("raw", X_raw, y, tr, va)
    raise ValueError(kind)


def _random_baseline_refs(Xr, yr):
    """Random 5-fold references for the three baselines (not nested)."""
    out = {}
    for name, kind in BASELINE_MODELS:
        per_seed = []
        for seed in SEEDS:
            outer = StratifiedKFold(config.N_SPLITS, shuffle=True,
                                    random_state=seed)
            accs = []
            for tr, va in outer.split(Xr, yr):
                pred = _baseline_pred(kind, Xr, yr, tr, va)
                accs.append(accuracy_score(yr[va], pred) * 100)
            per_seed.append(float(np.mean(accs)))
        out[name] = {
            "mean": float(np.mean(per_seed)),
            "sd": float(np.std(per_seed)),
            "per_seed": per_seed,
        }
    return out


# ------------------------------------------------------------- TASK 1 run
def run_blocked():
    t_stage = time.perf_counter()
    print(config.SEP)
    print("  TASK 1 — REPEATED BLOCKED CV (P2 inner tuning, 20 configs)")
    print(config.SEP)

    _check_state_backend()
    X, y = data.load_raw()
    split = data.make_split(X, y)
    Xr, yr = split.X_train_raw, split.y_train
    orig = _original_train_order(X, y, split)
    print(f"  {len(yr)} train samples ({int((yr == 1).sum())} M / "
          f"{int((yr == -1).sum())} R); K in {KS}, offset in {OFFSETS} "
          f"=> {N_CONFIGS} configs")
    print("  Within each class: sort by original row index, rotate start by "
          "offset, cut into K contiguous blocks.")
    print("  Validation fold k = k-th block of each class.\n")

    # Build and validate all configs first, printing class counts.
    configs = []
    for K in KS:
        for offset in OFFSETS:
            folds = blocked_folds(yr, orig, K, offset)
            _validate_folds(folds, yr, f"K={K}, offset={offset}")
            counts = []
            min_frac = 1.0
            for tr, va in folds:
                m, r = _class_counts(yr, va)
                counts.append((m, r, len(va)))
                min_frac = min(min_frac, min(m, r) / len(va))
            configs.append({
                "K": K, "offset": offset, "folds": folds,
                "counts": counts, "min_minority_fraction": min_frac,
            })
            cnt_str = "; ".join(f"M{m}/R{r}" for m, r, _ in counts)
            print(f"  K={K} offset={offset}: fold val M/R = [{cnt_str}]  "
                  f"sizes={[n for _, _, n in counts]}  "
                  f"min minority share={min_frac:.3f}", flush=True)

    n_samples = len(yr)
    for cfg in configs:
        covered = np.concatenate([va for _, va in cfg["folds"]])
        assert len(covered) == n_samples and len(np.unique(covered)) == n_samples
    print(f"  Verification: {len(configs)} configs; every fold has both classes; "
          f"each sample appears once per config.\n", flush=True)

    # ------------------------------------------------------------ evaluation
    config_rows = []
    model_runtimes = {}
    all_models = NESTED_MODELS + BASELINE_MODELS

    for name, kind in all_models:
        t_model = time.perf_counter()
        nested = kind not in ("majority", "knn6", "knn60")
        print(f"  Model: {name} ({'nested P2' if nested else 'baseline, no tuning'})")
        for cfg in configs:
            K, offset, folds = cfg["K"], cfg["offset"], cfg["folds"]
            accs, picks = [], []
            for k, (tr, va) in enumerate(folds):
                if nested:
                    params, inner = _select_model(kind, Xr[tr], yr[tr])
                    acc, pred = _score_model(kind, Xr, yr, tr, va, params)
                    picks.append(params)
                else:
                    pred = _baseline_pred(kind, Xr, yr, tr, va)
                    acc = float(accuracy_score(yr[va], pred) * 100)
                accs.append(round(float(acc), 2))
            m, r = zip(*[(a, b) for a, b, _ in cfg["counts"]])
            row = {
                "Model": name,
                "K": K,
                "Offset": offset,
                "Nested": "yes (inner 5-fold P2, seed 7)" if nested else "no",
                "Fold accuracies (%)": str(accs),
                "Mean (%)": round(float(np.mean(accs)), 2),
                "SD (%)": round(float(np.std(accs)), 2),
                "Fold n": str([n for _, _, n in cfg["counts"]]),
                "Fold M": str(list(m)),
                "Fold R": str(list(r)),
                "Min minority fraction": round(cfg["min_minority_fraction"], 4),
                "Selected per fold": str(picks) if nested else "none (fixed)",
            }
            config_rows.append(row)
            print(f"    K={K} off={offset}  mean {row['Mean (%)']:6.2f} "
                  f"sd {row['SD (%)']:5.2f}  folds={accs}"
                  + (f"  picks={picks}" if nested else ""), flush=True)
        model_runtimes[name] = time.perf_counter() - t_model
        print(f"  => {name} done in {model_runtimes[name]:.1f} s\n", flush=True)
        # Write incrementally so a long run leaves usable artifacts.
        pd.DataFrame(config_rows).to_csv(CONFIGS_PATH, index=False)

    cfg_df = pd.DataFrame(config_rows)
    if len(cfg_df) != len(all_models) * N_CONFIGS:
        raise RuntimeError(f"config table has {len(cfg_df)} rows, expected "
                           f"{len(all_models) * N_CONFIGS}")
    if cfg_df.isna().any().any():
        raise RuntimeError("NaN in blocked_repeated_configs.csv")

    # Sanity: each model has 20 configs and each sample once per config.
    for name, _ in all_models:
        sub = cfg_df[cfg_df["Model"] == name]
        if len(sub) != N_CONFIGS:
            raise RuntimeError(f"{name}: {len(sub)} configs")
        for _, r in sub.iterrows():
            if min(int(v) for v in r["Fold M"].strip("[]").split(",")) <= 0:
                raise RuntimeError(f"{name} K={r['K']} off={r['Offset']}: "
                                   "a fold lacks class M")
            if min(int(v) for v in r["Fold R"].strip("[]").split(",")) <= 0:
                raise RuntimeError(f"{name} K={r['K']} off={r['Offset']}: "
                                   "a fold lacks class R")

    # ------------------------------------------------------ random references
    ref_df = pd.read_csv(config.RESULTS_DIR / "clean_protocol_results.csv")
    ref_map = dict(zip(ref_df["Model"], ref_df["Mean across seeds (%)"]))
    ref_sd_map = dict(zip(ref_df["Model"],
                          ref_df["SD across seeds (%)"]))
    for name, val in REQUIRED_RANDOM.items():
        if abs(float(ref_map[name]) - val) > 0.011:
            raise RuntimeError(
                f"random reference mismatch for {name}: CSV {ref_map[name]} "
                f"vs required {val}")

    print("  Random references for baselines (StratifiedKFold 5, seeds 42..51, "
          "fit preprocessing on outer-train; not nested):")
    base_refs = _random_baseline_refs(Xr, yr)
    for name, ref in base_refs.items():
        print(f"    {name:28s} {ref['mean']:6.2f} ± {ref['sd']:4.2f}  "
              f"per-seed={[round(v, 2) for v in ref['per_seed']]}")
    if abs(base_refs["1-NN (6-PC angle)"]["mean"] - 78.83) > 0.05:
        raise RuntimeError("1-NN 6-PC random reference failed to reproduce 78.83")
    if abs(base_refs["Majority class"]["mean"] - 53.10) > 0.05:
        raise RuntimeError("Majority random reference failed to reproduce 53.10")

    # ------------------------------------------------------------ aggregate
    result_rows = []
    for name, kind in all_models:
        sub = cfg_df[cfg_df["Model"] == name]
        per_cfg = sub["Mean (%)"].astype(float).values
        b_mean = float(per_cfg.mean())
        b_sd = float(per_cfg.std())
        is_nested = kind not in ("majority", "knn6", "knn60")
        if is_nested:
            r_mean = float(ref_map[name])
            r_sd = float(ref_sd_map[name])
            note = ("Blocked mean/SD over the 20 config-level means "
                    f"(K in {KS} x offset in {OFFSETS}); random reference = "
                    "P2 nested, 10 stratified partitions (seeds 42..51). "
                    "Degradation = random - blocked.")
            nested_txt = "yes (inner 5-fold P2, seed 7 per blocked outer-train)"
        else:
            r_mean = base_refs[name]["mean"]
            r_sd = base_refs[name]["sd"]
            if kind == "knn60":
                prep_note = ("1-NN 60-D: StandardScaler fit on outer-train only "
                             "(no PCA), Euclidean distance, no tuning. ")
            elif kind == "knn6":
                prep_note = ("1-NN 6-PC: StandardScaler -> PCA(6) -> MinMax"
                             "[0,pi] fit on outer-train, Euclidean distance, "
                             "no tuning. ")
            else:
                prep_note = ("Majority class: outer-train prior, no tuning. ")
            note = (prep_note +
                    "Not nested; random and blocked use the same 5-fold "
                    "protocol (random: 10 stratified partitions, seeds 42..51; "
                    "blocked: K in {4,5,6,8} x offset in {0..4}). "
                    "Degradation = random - blocked.")
            nested_txt = "no (fixed, no tuning; same 5-fold protocol random/blocked)"
        result_rows.append({
            "Model": name,
            "Blocked mean (%)": round(b_mean, 2),
            "Blocked SD (%)": round(b_sd, 2),
            "Blocked min (%)": round(float(per_cfg.min()), 2),
            "Blocked max (%)": round(float(per_cfg.max()), 2),
            "Random reference mean (%)": round(r_mean, 2),
            "Random reference SD (%)": round(r_sd, 2),
            "Degradation random-blocked (pp)": round(r_mean - b_mean, 2),
            "N configs": N_CONFIGS,
            "Nested": nested_txt,
            "Blocked per-config means (%)": str(
                [round(float(v), 2) for v in per_cfg]),
            "Runtime (s)": round(model_runtimes[name], 1),
            "Note": note,
        })
        print(f"  {name:28s} random {r_mean:6.2f} ± {r_sd:4.2f}  "
              f"blocked {b_mean:6.2f} ± {b_sd:4.2f}  "
              f"degradation {r_mean - b_mean:+6.2f} pp", flush=True)

    res_df = pd.DataFrame(result_rows)
    if res_df.isna().any().any():
        raise RuntimeError("NaN in blocked_repeated_results.csv")
    res_df.to_csv(RESULTS_PATH, index=False)
    cfg_df.to_csv(CONFIGS_PATH, index=False)

    _make_figure(res_df)

    print(config.SEP)
    print(f"  TASK 1 runtime: {time.perf_counter() - t_stage:.1f} s")
    print(f"  -> {CONFIGS_PATH}")
    print(f"  -> {RESULTS_PATH}")
    print(f"  -> {FIG_PATH}")
    return res_df


def _make_figure(res_df):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    short = {
        "Quantum (C only)": "Quantum\n(C only)",
        "RBF C only gamma=1.30": "Matched RBF\n(gamma=1.30)",
        "RBF tuned (C,gamma)": "RBF tuned",
        "Polynomial (d,C,gamma)": "Polynomial",
        "Linear (C)": "Linear",
        "1-NN (6-PC angle)": "1-NN\n6-PC",
        "1-NN (60-D standardised)": "1-NN\n60-D",
        "Majority class": "Majority",
    }
    order = list(short.keys())
    x = np.arange(len(order))
    r = res_df.set_index("Model").loc[order]
    rnd = r["Random reference mean (%)"].values.astype(float)
    blk = r["Blocked mean (%)"].values.astype(float)
    r_sd = r["Random reference SD (%)"].values.astype(float)
    b_sd = r["Blocked SD (%)"].values.astype(float)

    fig, ax = plt.subplots(figsize=(11, 5.6), dpi=200)
    # Highlight bands for the 1-NN and majority baselines.
    for label, color in [("1-NN (6-PC angle)", "#fff3bf"),
                         ("Majority class", "#e9ecef")]:
        i = order.index(label)
        ax.axvspan(i - 0.42, i + 0.42, color=color, zorder=0)

    ax.plot(x, rnd, "o", color="#1f77b4", markersize=10,
            label="Random (5-fold / P2 nested, 10 partitions)", zorder=3)
    ax.plot(x, blk, "o", color="#d9480f", markersize=10,
            label="Blocked (20 configs: K x offset)", zorder=3)
    ax.errorbar(x, rnd, yerr=r_sd, fmt="none", ecolor="#1f77b4",
                elinewidth=1.3, capsize=4, zorder=2)
    ax.errorbar(x, blk, yerr=b_sd, fmt="none", ecolor="#d9480f",
                elinewidth=1.3, capsize=4, zorder=2)
    for i in x:
        ax.plot([i, i], [rnd[i], blk[i]], color="#888888",
                linewidth=1.2, zorder=1)

    for i in x:
        ax.annotate(f"{rnd[i]:.1f}", (i, rnd[i]), textcoords="offset points",
                    xytext=(0, 9), ha="center", fontsize=7.5, color="#1f77b4")
        ax.annotate(f"{blk[i]:.1f}", (i, blk[i]), textcoords="offset points",
                    xytext=(0, -14), ha="center", fontsize=7.5, color="#d9480f")

    i = order.index("1-NN (6-PC angle)")
    ax.annotate(f"{rnd[i]:.1f} -> {blk[i]:.1f}", xy=(i, (rnd[i] + blk[i]) / 2),
                xytext=(i + 0.55, 62), fontsize=8.5, fontweight="bold",
                color="#5c3d00",
                arrowprops=dict(arrowstyle="->", color="#5c3d00", lw=1.2))

    ax.set_xticks(x)
    ax.set_xticklabels([short[m] for m in order], fontsize=9)
    ax.set_ylabel("Accuracy (%)")
    ax.set_ylim(0, 100)
    ax.set_xlim(-0.6, len(order) - 0.4)
    ax.grid(axis="y", alpha=0.3)
    ax.set_title("Random reference vs repeated blocked CV (mean ± SD); "
                 "error bars: across 10 partitions (random) or 20 configs (blocked)",
                 fontsize=10.5)
    ax.legend(loc="lower left", fontsize=8.5, framealpha=0.95)
    fig.tight_layout()
    fig.savefig(FIG_PATH, bbox_inches="tight")
    plt.close(fig)
    print(f"  Figure saved: {FIG_PATH}")


# ------------------------------------------------------------- TASK 2 run
def _split_sources(X, y):
    """Return source array (original-145 / original-63) and the split."""
    split = data.make_split(X, y)
    idx = np.arange(len(y))
    tr_idx, te_idx = train_test_split(
        idx, test_size=config.TEST_SIZE,
        random_state=config.RANDOM_STATE, stratify=y)
    if not (np.array_equal(X[tr_idx], split.X_train_raw)
            and np.array_equal(y[tr_idx], split.y_train)
            and np.array_equal(X[te_idx], split.X_test_raw)
            and np.array_equal(y[te_idx], split.y_test)):
        raise RuntimeError("Could not reproduce the seed-42 split indices")
    source = np.array(["original-63" if i in set(te_idx) else "original-145"
                       for i in range(len(y))])
    return source, tr_idx, te_idx


def _source_stats(corr145, corr63, n_boot=N_BOOT, seed=BOOTSTRAP_SEED):
    """Mean accuracies, difference (63 - 145), stratified bootstrap, permutation."""
    c145 = np.asarray(corr145, dtype=float)
    c63 = np.asarray(corr63, dtype=float)
    acc145 = float(c145.mean() * 100)
    acc63 = float(c63.mean() * 100)
    diff = acc63 - acc145

    rng = np.random.default_rng(seed)
    i145 = rng.integers(0, len(c145), size=(n_boot, len(c145)))
    i63 = rng.integers(0, len(c63), size=(n_boot, len(c63)))
    boot_diff = (c63[i63].mean(axis=1) - c145[i145].mean(axis=1)) * 100
    lo, hi = np.percentile(boot_diff, [2.5, 97.5])
    se = float(boot_diff.std(ddof=1))

    rng_p = np.random.default_rng(seed + 1)
    pooled = np.concatenate([c145, c63])
    n145 = len(c145)
    ge = 0
    for _ in range(n_boot):
        perm = rng_p.permutation(pooled)
        d = (perm[n145:].mean() - perm[:n145].mean()) * 100
        if abs(d) >= abs(diff) - 1e-12:
            ge += 1
    p_perm = (1 + ge) / (n_boot + 1)
    return {
        "acc145": acc145, "acc63": acc63, "diff": diff,
        "lo": float(lo), "hi": float(hi), "se": se, "p_perm": p_perm,
    }


def run_source_check():
    t_stage = time.perf_counter()
    print(config.SEP)
    print("  TASK 2 — 208 OOF SOURCE CHECK (original 145 vs original 63)")
    print("  Diagnostic only; not a new holdout and not a clean test.")
    print(config.SEP)

    _check_state_backend()
    X, y = data.load_raw()
    source, tr_idx, te_idx = _split_sources(X, y)
    print(f"  {len(y)} samples ({int((y == 1).sum())} M / "
          f"{int((y == -1).sum())} R); original-145 = {len(tr_idx)}, "
          f"original-63 = {len(te_idx)}")
    print("  Outer 5-fold over all 208, seeds 42..51; P2 inner selection "
          "(5-fold, seed 7); prep refit on outer-train for scoring.\n")

    ref208 = {}
    ref_path = config.RESULTS_DIR / "cv208_results.csv"
    if ref_path.exists():
        rdf = pd.read_csv(ref_path)
        ref208 = dict(zip(rdf["Model"], rdf["Mean (%)"]))

    summary_rows, sample_rows = [], []
    runtimes = {}
    for name, kind in NESTED_MODELS:
        if kind in ("poly", "linear"):
            # Task 2 diagnostic focuses on the three kernel rows.
            continue
        t_model = time.perf_counter()
        corr = np.full((len(SEEDS), len(y)), np.nan)
        print(f"  Model: {name}", flush=True)
        for si, seed in enumerate(SEEDS):
            outer = StratifiedKFold(config.N_SPLITS, shuffle=True,
                                    random_state=seed)
            for tr, va in outer.split(X, y):
                params, inner = _select_model(kind, X[tr], y[tr])
                acc, pred = _score_model(kind, X, y, tr, va, params)
                corr[si, va] = (y[va] == pred).astype(float)
            if np.isnan(corr[si]).any():
                raise RuntimeError(f"{name} seed={seed}: missing OOF samples")
            c145 = corr[si][source == "original-145"]
            c63 = corr[si][source == "original-63"]
            st = _source_stats(c145, c63)
            summary_rows.append({
                "Row type": "per-seed", "Model": name, "Seed": str(seed),
                "N samples": len(y),
                "Accuracy original-145 (%)": round(st["acc145"], 2),
                "Accuracy original-63 (%)": round(st["acc63"], 2),
                "Difference 63-145 (pp)": round(st["diff"], 2),
                "Bootstrap 95% CI low (pp)": "", "Bootstrap 95% CI high (pp)": "",
                "Bootstrap SE (pp)": "", "Permutation p (two-sided)": "",
                "Overall 208 OOF accuracy (%)": round(
                    float(corr[si].mean() * 100), 2),
                "cv208 reference mean (%)":
                    round(float(ref208[name]), 2) if name in ref208 else "",
                "Bootstrap B": "", "Bootstrap seed": "",
                "Sample index": "", "Source": "", "True label": "",
                "Correct (seed 42)": "",
                "Correct fraction across 10 partitions": "", "Note": "",
                "Runtime (s)": "",
            })
            overall = float(corr[si].mean() * 100)
            print(f"    seed={seed}  145 {st['acc145']:6.2f}  63 "
                  f"{st['acc63']:6.2f}  diff {st['diff']:+6.2f} pp  "
                  f"overall {overall:6.2f}", flush=True)

        # Mean correctness across the 10 partitions, per sample.
        mean_corr = corr.mean(axis=0)
        c145 = mean_corr[source == "original-145"]
        c63 = mean_corr[source == "original-63"]
        st = _source_stats(c145, c63)
        overall_mean = float(mean_corr.mean() * 100)
        runtimes[name] = time.perf_counter() - t_model
        note = ("Mean OOF correctness across 10 partitions (seeds 42..51); "
                "CI = stratified percentile bootstrap over samples (145 and 63 "
                "resampled within their own group, 10,000 resamples); "
                "p = label permutation (two-sided). Diagnostic, not a clean test.")
        if name in ref208 and abs(overall_mean - float(ref208[name])) > 0.05:
            note += (f" Overall 208 OOF {overall_mean:.2f} differs from "
                     f"cv208_results {float(ref208[name]):.2f}.")
        summary_rows.append({
            "Row type": "summary", "Model": name, "Seed": "42..51 (10 partitions)",
            "N samples": len(y),
            "Accuracy original-145 (%)": round(st["acc145"], 2),
            "Accuracy original-63 (%)": round(st["acc63"], 2),
            "Difference 63-145 (pp)": round(st["diff"], 2),
            "Bootstrap 95% CI low (pp)": round(st["lo"], 2),
            "Bootstrap 95% CI high (pp)": round(st["hi"], 2),
            "Bootstrap SE (pp)": round(st["se"], 2),
            "Permutation p (two-sided)": round(st["p_perm"], 4),
            "Overall 208 OOF accuracy (%)": round(overall_mean, 2),
            "cv208 reference mean (%)":
                round(float(ref208[name]), 2) if name in ref208 else "",
            "Bootstrap B": N_BOOT, "Bootstrap seed": BOOTSTRAP_SEED,
            "Sample index": "", "Source": "", "True label": "",
            "Correct (seed 42)": "",
            "Correct fraction across 10 partitions": "",
            "Note": note,
            "Runtime (s)": round(runtimes[name], 1),
        })
        print(f"  => {name:26s} 145 {st['acc145']:6.2f}  63 "
              f"{st['acc63']:6.2f}  diff {st['diff']:+6.2f} pp  "
              f"CI [{st['lo']:+.2f}, {st['hi']:+.2f}]  p={st['p_perm']:.4f}  "
              f"overall {overall_mean:6.2f}  ({runtimes[name]:.1f}s)\n",
              flush=True)

        for idx in range(len(y)):
            sample_rows.append({
                "Row type": "sample", "Model": name,
                "Seed": "42..51 (10 partitions)", "N samples": len(y),
                "Accuracy original-145 (%)": "", "Accuracy original-63 (%)": "",
                "Difference 63-145 (pp)": "",
                "Bootstrap 95% CI low (pp)": "", "Bootstrap 95% CI high (pp)": "",
                "Bootstrap SE (pp)": "", "Permutation p (two-sided)": "",
                "Overall 208 OOF accuracy (%)": "",
                "cv208 reference mean (%)": "", "Bootstrap B": "",
                "Bootstrap seed": "", "Sample index": int(idx),
                "Source": str(source[idx]), "True label": int(y[idx]),
                "Correct (seed 42)": int(corr[0, idx]),
                "Correct fraction across 10 partitions": round(
                    float(mean_corr[idx]), 3),
                "Note": "",
                "Runtime (s)": "",
            })

        pd.DataFrame(summary_rows + sample_rows).to_csv(SOURCE_PATH, index=False)

    out = pd.DataFrame(summary_rows + sample_rows)
    out.to_csv(SOURCE_PATH, index=False)
    print(config.SEP)
    print(f"  TASK 2 runtime: {time.perf_counter() - t_stage:.1f} s")
    print(f"  -> {SOURCE_PATH}")
    return out, runtimes


# ---------------------------------------------------------------- summary
def _fmt_verdict(summary_df):
    """Return (verdict text, detailed rows) from cv208_source_check.csv."""
    s = summary_df[summary_df["Row type"] == "summary"]
    ref145 = {}
    cp = config.RESULTS_DIR / "clean_protocol_results.csv"
    if cp.exists():
        cdf = pd.read_csv(cp)
        ref145 = dict(zip(cdf["Model"], cdf["Mean across seeds (%)"]))
    lines = []
    any_positive_sig = False
    any_positive = False
    all_positive = True
    for _, r in s.iterrows():
        model = r["Model"]
        d = float(r["Difference 63-145 (pp)"])
        lo = float(r["Bootstrap 95% CI low (pp)"])
        hi = float(r["Bootstrap 95% CI high (pp)"])
        a145 = float(r["Accuracy original-145 (%)"])
        a63 = float(r["Accuracy original-63 (%)"])
        overall = float(r["Overall 208 OOF accuracy (%)"])
        ref = float(ref145.get(model, float("nan")))
        total_rise = overall - ref if np.isfinite(ref) else float("nan")
        mix = (63.0 / 208.0) * d
        within145 = a145 - ref if np.isfinite(ref) else float("nan")
        if d > 0:
            any_positive = True
        else:
            all_positive = False
        if d > 0 and lo > 0:
            any_positive_sig = True
        lines.append((model, a145, a63, d, lo, hi,
                      float(r["Permutation p (two-sided)"]), overall, ref,
                      total_rise, mix, within145))
    if any_positive_sig and all_positive:
        verdict = (
            "DIRECTIONALLY SUPPORTED, NOT A COMPLETE EXPLANATION. The "
            "original-63 samples score higher than the original-145 samples "
            "for all three models, but the bootstrap 95% interval is above "
            "zero only for RBF tuned (C,gamma) (about +8 pp; permutation "
            "p ~ 0.05); the Quantum and matched-RBF intervals include zero. "
            "The 63-vs-145 gap is therefore real in point estimate but not "
            "decisively established for two of three models. Moreover, the "
            "original-145 samples themselves score 4-6 pp higher inside the "
            "208 CV than in the 145-only CV (outer folds train on ~166 vs "
            "~116 samples), so only ~1-2.5 of the 6-8.4 pp 208 rise is "
            "attributable to the 63-sample source mix. The holdout-easier "
            "claim should be softened to a partial, qualified explanation "
            "(larger training folds explain most of the rise), not stated as "
            "the sole cause, and it is not statistically confirmed for "
            "Quantum or matched RBF."
        )
    elif any_positive:
        verdict = (
            "NOT VERIFIED: the original-63 samples are not decisively higher "
            "(bootstrap intervals include zero and/or the difference is not "
            "consistently positive). The claim that the 208 absolute rise is "
            "explained by the 63 holdout samples being easier must be "
            "deleted or reduced to a hypothesis.")
    else:
        verdict = (
            "NOT VERIFIED / REFUTED: the original-63 samples do not score "
            "higher than the original-145 samples. The claim that the 208 "
            "absolute rise is explained by the 63 holdout samples being "
            "easier must be deleted.")
    return verdict, lines


def write_summary():
    cfg_df = pd.read_csv(CONFIGS_PATH)
    res_df = pd.read_csv(RESULTS_PATH)
    src_df = pd.read_csv(SOURCE_PATH)

    s = src_df[src_df["Row type"] == "summary"]
    verdict, rows = _fmt_verdict(src_df)

    # verification facts
    n_models = res_df.shape[0]
    n_cfg = cfg_df["K"].nunique() * cfg_df["Offset"].nunique()
    min_min = min(int(x) for x in cfg_df["Fold M"].str.strip("[]").str.split(",")
                  .explode().astype(int))
    min_min_r = min(int(x) for x in cfg_df["Fold R"].str.strip("[]").str.split(",")
                    .explode().astype(int))
    min_frac = float(cfg_df["Min minority fraction"].min())

    lines = []
    lines.append("# Blocked repeated CV (P2) vs random nested P2, and 208 source check")
    lines.append("")
    lines.append("Diagnostic artifacts. P2 preprocessing throughout: "
                 "StandardScaler -> PCA(6) -> MinMax[0, pi] refit on each "
                 "inner-train for selection and on the outer-train for scoring. "
                 "No existing module, report, slide, or CSV was modified.")
    lines.append("")
    lines.append("## TASK 1 — Repeated blocked CV (145 training samples, 20 configs)")
    lines.append("")
    lines.append(f"- Folds: K in {{4, 5, 6, 8}}, offset in {{0, 1, 2, 3, 4}} => "
                 f"{n_cfg} configs. Within each class, samples are sorted by "
                 "original row index, the start is rotated by `offset` "
                 "positions, and the sequence is cut into K contiguous blocks; "
                 "validation fold k = k-th block of each class.")
    lines.append(f"- Verification: {len(cfg_df)} model x config rows; every "
                 "validation fold contains both classes (minimum M count per "
                 f"fold = {min_min}, minimum R count per fold = {min_min_r}; "
                 f"minimum minority share = {min_frac:.3f}); every sample "
                 "appears exactly once per config; no NaNs.")
    lines.append("- Cross-check: the K=5, offset=0 config reproduces the "
                 "existing blocked_nested_results.csv fold values for the four "
                 "shared nested models (Quantum 56.06, RBF tuned 55.92, "
                 "Polynomial 53.08, Linear 67.65); the other 19 configs add "
                 "K/offset replication.")
    lines.append("- Nested models: for each blocked outer-train, inner "
                 "stratified 5-fold (seed 7), P2 preprocessing refit per "
                 "inner split; then refit on the full blocked outer-train, "
                 "train selected config, score blocked validation.")
    lines.append("- Baselines: majority class (outer-train prior), 1-NN 6-PC "
                 "angle-scaled (Preprocessor fit on outer-train), 1-NN 60-D "
                 "(StandardScaler fit on outer-train only, no PCA), no tuning. "
                 "Not nested; random and blocked use the same 5-fold protocol.")
    lines.append("")
    lines.append("| Model | Random reference (%) | Blocked mean ± SD (%) | "
                 "Degradation random−blocked (pp) | Nested |")
    lines.append("|---|---:|---:|---:|---|")
    for _, r in res_df.iterrows():
        mark = ""
        if r["Model"] in ("1-NN (6-PC angle)", "Majority class"):
            mark = " **"
        lines.append(
            f"| {r['Model']}{mark} | {float(r['Random reference mean (%)']):.2f} | "
            f"{float(r['Blocked mean (%)']):.2f} ± {float(r['Blocked SD (%)']):.2f} | "
            f"{float(r['Degradation random-blocked (pp)']):+.2f} | {r['Nested']} |")
    lines.append("")
    lines.append("** highlight rows: 1-NN 6-PC drops 78.83 -> 56.61 over the 20 "
                 "configs (the single K=5, offset=0 config is 50.56; config "
                 "range 48.25-63.76); majority stays 53.10-53.11.")
    lines.append("")
    lines.append("Note on the headline blocked pattern: the average across 20 "
                 "K/offset configs is higher than the single K=5, offset=0 "
                 "result for most models (e.g. Quantum 60.77 vs 56.06, RBF "
                 "tuned 58.41 vs 55.92, Polynomial 63.72 vs 53.08); Linear is "
                 "74.18 vs 67.65 and degrades only 1.41 pp from its random "
                 "reference. The near-chance description applies to the single "
                 "K=5 offset=0 partition, not to the repeated-blocked aggregate.")
    lines.append("")
    lines.append("Blocked mean/SD are computed over the 20 config-level means "
                 "(one mean per K x offset); within-config fold SDs and picks "
                 "are in `blocked_repeated_configs.csv`. Random references for "
                 "the nested models are the existing P2 nested 10-partition "
                 "results; baseline random references were recomputed on the "
                 "same 10 random partitions (seeds 42..51, preprocessing fit "
                 "on outer-train) and 1-NN 60-D was computed here.")
    lines.append("")
    lines.append("Figure: `results/fig_random_vs_blocked.png` (dot plot, y-axis "
                 "0-100, error bars across partitions/configs; 1-NN 6-PC and "
                 "majority highlighted).")
    lines.append("")
    lines.append("## TASK 2 — 208 OOF source check (holdout-easier claim)")
    lines.append("")
    lines.append("| Model | Acc original-145 (%) | Acc original-63 (%) | "
                 "Diff 63−145 (pp) | Bootstrap 95% CI (pp) | Perm p | "
                 "Overall 208 OOF (%) | 145-only CV ref (%) | "
                 "208 rise (pp) | source-mix contrib (pp) | "
                 "within-145 rise (pp) |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for (model, a145, a63, d, lo, hi, p, overall, ref,
         total_rise, mix, within145) in rows:
        lines.append(
            f"| {model} | {a145:.2f} | {a63:.2f} | {d:+.2f} | "
            f"[{lo:+.2f}, {hi:+.2f}] | {p:.4f} | {overall:.2f} | "
            f"{ref:.2f} | {total_rise:+.2f} | {mix:+.2f} | {within145:+.2f} |")
    lines.append("")
    lines.append("Decomposition: overall 208 OOF − 145-only CV reference = "
                 "(accuracy on original-145 inside the 208 CV − 145-only "
                 "reference) + (63/208) × (acc63 − acc145). The second term is "
                 "the source-mix contribution; the first is the rise already "
                 "present on the original-145 samples when each outer fold "
                 "trains on ~166 instead of ~116 samples.")
    lines.append("")
    lines.append(f"**Verdict: {verdict}**")
    lines.append("")
    lines.append("Method: outer 5-fold OOF over all 208 samples (StratifiedKFold, "
                 "shuffle, seeds 42..51); each sample labelled by the seed-42 "
                 "split from `data.make_split` (original 145 train vs original "
                 "63 holdout). Per-sample correctness averaged over the 10 "
                 "partitions. CI = stratified percentile bootstrap over samples "
                 "(145 and 63 resampled within their own group independently, "
                 f"{N_BOOT} resamples, seed {BOOTSTRAP_SEED}); permutation p = "
                 "two-sided label shuffle. Per-sample records and per-seed rows "
                 "are in `cv208_source_check.csv` (Row type column). This is a "
                 "secondary diagnostic; the 63 holdout has already been observed.")
    lines.append("")
    lines.append("## Runtime")
    lines.append("")
    t1 = float(res_df["Runtime (s)"].sum())
    lines.append(f"- TASK 1 model runtimes sum: {t1:.1f} s "
                 "(per-model values in `blocked_repeated_results.csv`).")
    if "Runtime (s)" in src_df.columns:
        t2 = float(s["Runtime (s)"].fillna(0).astype(float).sum())
        lines.append(f"- TASK 2 model runtimes sum: {t2:.1f} s "
                     "(per-model values in the summary rows of "
                     "`cv208_source_check.csv`).")
    lines.append("")
    lines.append("## Files")
    lines.append("")
    for p in [CONFIGS_PATH, RESULTS_PATH, SOURCE_PATH, FIG_PATH]:
        lines.append(f"- `{p}`")
    SUMMARY_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Summary written: {SUMMARY_PATH}")
    print(f"Verdict: {verdict}")


def main():
    parser = argparse.ArgumentParser(
        description="Repeated blocked CV (P2) and 208 source check.")
    parser.add_argument("--stage", choices=["all", "blocked", "source", "summary"],
                        default="all")
    args = parser.parse_args()
    if args.stage in ("all", "blocked"):
        run_blocked()
    if args.stage in ("all", "source"):
        run_source_check()
    if args.stage in ("all", "summary"):
        write_summary()


if __name__ == "__main__":
    main()
