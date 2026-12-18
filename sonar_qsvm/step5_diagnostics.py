"""Step 5 diagnostics for the sonar QSVM project.

All diagnostics in this module are defined after the exploratory phase; they are
not pre-registered.  Only the 145 training samples of the project split are used,
with the 63-sample holdout untouched.

Tasks
-----
1. Selection bias vs grid size: bias = flat CV - clean nested (P2), paired by
   partition, for Quantum C-only (6 configs), Linear (7), RBF C-only gamma=1.30
   (6), Polynomial (20), RBF tuned (48).  Writes results/grid_bias.csv and
   results/fig_selection_bias_grid.png.
2. Ablation deltas under P2: paired per-seed deltas and 10,000-resample
   partition bootstrap 95% CIs for the requested contrasts among Full quantum,
   RY-only, Entangling-only, RBF gamma=0.25 and RBF gamma=1.30.  Writes
   results/ablation_p2_deltas.csv.
3. CKA at the same bandwidth: summarizes the existing CKA / debiased HSIC
   artifacts at gamma=1.30 and the 209-gamma RBF envelope; no new CKA run.
4. Preprocessing drift ablation under P2 for Quantum C-only and matched RBF
   gamma=1.30 on 10 partitions (outer seeds 42..51, inner 5-fold seed 7):
   current, robust, quantile-normal, common-scale, and no_minmax.  Writes
   results/preprocessing_ablation.csv and results/step5_summary.md.

Uncertainty
-----------
All intervals in tasks 1, 2 and 4 are paired percentile bootstrap intervals
(10,000 resamples) over the 10 partition means, seed 20261217.  They quantify
partition/fold-split noise only; they are NOT data-sampling intervals over the
145 training samples and are not a substitute for the pooled H11 bootstrap.

Run:
    python -m sonar_qsvm.step5_diagnostics
"""

import argparse
import ast
import time

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.metrics import accuracy_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import (MinMaxScaler, QuantileTransformer,
                                   RobustScaler, StandardScaler)
from sklearn.svm import SVC

from . import config, data
from .clean_protocol import _states
from .models import linear_grid, poly_grid, rbf_grid
from .preprocessing import Preprocessor
from .quantum_kernel import feature_map, gram

SEEDS = list(range(config.RANDOM_STATE, config.RANDOM_STATE + 10))
N_BOOT = 10_000
BOOTSTRAP_SEED = 20261217
MATCHED_GAMMA = 1.30
QUANTILE_N_QUANTILES = 100

RESULTS_DIR = config.RESULTS_DIR
GRID_BIAS_PATH = RESULTS_DIR / "grid_bias.csv"
GRID_FIG_PATH = RESULTS_DIR / "fig_selection_bias_grid.png"
ABLATION_PATH = RESULTS_DIR / "ablation_p2_deltas.csv"
PREP_PATH = RESULTS_DIR / "preprocessing_ablation.csv"
SUMMARY_PATH = RESULTS_DIR / "step5_summary.md"

FLAT_SUMMARY_PATH = RESULTS_DIR / "flat_repeats_clean_summary.csv"
CLEAN_RESULTS_PATH = RESULTS_DIR / "clean_protocol_results.csv"
P2_ABLATION_PATH = RESULTS_DIR / "p2_6pc_ablation.csv"
CKA_GAMMA_PATH = RESULTS_DIR / "cka_gamma_labels.csv"
HSIC_PATH = RESULTS_DIR / "debiased_hsic_labels.csv"

_BOOT_RNG = np.random.default_rng(BOOTSTRAP_SEED)
BOOT_IDX = _BOOT_RNG.integers(0, len(SEEDS), size=(N_BOOT, len(SEEDS)))

FOLD_NOISE_NOTE = (
    "95% CI: paired percentile bootstrap over the 10 partition means, "
    f"{N_BOOT:,} resamples, seed {BOOTSTRAP_SEED}; this is partition/fold "
    "noise only, not data-sampling uncertainty over the 145 samples. "
    "Means/SD are across the 10 partition means (population SD)."
)

GRID_NOTE = (
    "Bias = flat CV - clean nested, paired by partition (outer seeds 42..51). "
    "Clean nested refits StandardScaler/PCA6/MinMax on every inner-train and "
    "selects hyperparameters on inner-validation, removing both selection bias "
    "and the preprocessing leak of the flat protocol (which fit preprocessing "
    "once on outer-train and reused it for the inner selection folds). A "
    "positive bias is optimism of the flat protocol. " + FOLD_NOISE_NOTE
)

ABLATION_NOTE = (
    "P2: Preprocessor refit on every inner-train for selection; outer-train "
    "refit once for the outer score. Paired by partition (seeds 42..51, n=10). "
    "Per-seed arrays: clean_protocol_results.csv for Full quantum and RBF "
    "gamma=1.30, p2_6pc_ablation.csv (P2) for RY-only and RBF gamma=0.25. "
    + FOLD_NOISE_NOTE
)


# --------------------------------------------------------------------- helpers
def _arr(cell):
    """Parse a stored list-of-numbers cell into a float numpy array."""
    return np.asarray(ast.literal_eval(str(cell)), dtype=float)


def _r(x, nd=4):
    x = float(x)
    if abs(x) < 0.5 * 10 ** (-nd):
        return 0.0
    return round(x, nd)


def _bootstrap_stats(deltas):
    """Paired percentile bootstrap over the 10 partition pairs."""
    d = np.asarray(deltas, dtype=float)
    if d.shape != (len(SEEDS),):
        raise ValueError(f"expected {len(SEEDS)} partition values, got {d.shape}")
    boot = d[BOOT_IDX].mean(axis=1)
    return {
        "mean": float(d.mean()),
        "sd": float(d.std(ddof=0)),
        "se": float(boot.std(ddof=1)),
        "lo": float(np.percentile(boot, 2.5)),
        "hi": float(np.percentile(boot, 97.5)),
        "n_pos": int((d > 0).sum()),
    }


def _as_list_text(values, nd=2):
    return str([round(float(v), nd) for v in values])


# ------------------------------------------------------- task 1: grid selection
def grid_sizes():
    """Number of configs in each reported grid, read from the project grids."""
    return {
        "Quantum (C only)": len(config.QUANTUM_C_GRID),
        "Linear (C)": len(linear_grid()),
        "RBF C only gamma=1.30": len(config.RBF_C_GRID),
        "Polynomial (d,C,gamma)": len(poly_grid()),
        "RBF tuned (C,gamma)": len(rbf_grid()),
    }


def run_grid_bias():
    flat = pd.read_csv(FLAT_SUMMARY_PATH).set_index("Model")
    clean = pd.read_csv(CLEAN_RESULTS_PATH).set_index("Model")
    sizes = grid_sizes()
    order = [
        "Quantum (C only)",
        "Linear (C)",
        "RBF C only gamma=1.30",
        "Polynomial (d,C,gamma)",
        "RBF tuned (C,gamma)",
    ]
    rows = []
    for model in order:
        f = _arr(flat.loc[model, "Per-seed means"])
        c = _arr(clean.loc[model, "Per-seed means"])
        if len(f) != len(SEEDS) or len(c) != len(SEEDS):
            raise RuntimeError(f"{model}: expected 10 per-seed means")
        d = f - c
        st = _bootstrap_stats(d)
        rows.append({
            "Model": model,
            "Grid size": int(sizes[model]),
            "Flat CV mean (%)": _r(flat.loc[model, "Mean across seeds (%)"], 2),
            "Clean nested mean (%)": _r(
                clean.loc[model, "Mean across seeds (%)"], 2),
            "Bias flat - clean (pp)": _r(st["mean"], 2),
            "SD of per-seed bias (pp)": _r(st["sd"], 2),
            "CI low (pp)": _r(st["lo"], 2),
            "CI high (pp)": _r(st["hi"], 2),
            "Seeds bias > 0": st["n_pos"],
            "Per-seed bias (pp)": _as_list_text(d, 2),
            "Note": GRID_NOTE,
        })
        print(f"  {model:26s} grid={sizes[model]:2d}  bias={st['mean']:+.2f} "
              f"[{st['lo']:+.2f}, {st['hi']:+.2f}]  seeds+={st['n_pos']}/10")
    df = pd.DataFrame(rows)
    df.to_csv(GRID_BIAS_PATH, index=False)
    _make_grid_figure(df)
    return df


def _make_grid_figure(df):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8.6, 5.4))
    colors = {
        "Quantum (C only)": "#1f77b4",
        "Linear (C)": "#7f7f7f",
        "RBF C only gamma=1.30": "#d62728",
        "Polynomial (d,C,gamma)": "#9467bd",
        "RBF tuned (C,gamma)": "#2ca02c",
    }
    # Grid size 6 has two models; offset them slightly so both are visible.
    x_offsets = {
        "Quantum (C only)": 0.90,
        "RBF C only gamma=1.30": 1.10,
        "Linear (C)": 1.04,
        "Polynomial (d,C,gamma)": 1.00,
        "RBF tuned (C,gamma)": 1.00,
    }
    label_offsets = {
        "Quantum (C only)": (10, 34, "left"),
        "RBF C only gamma=1.30": (10, -22, "left"),
        "Linear (C)": (8, 20, "left"),
        "Polynomial (d,C,gamma)": (0, 16, "center"),
        "RBF tuned (C,gamma)": (-12, 16, "right"),
    }
    for _, row in df.iterrows():
        model = row["Model"]
        g = float(row["Grid size"])
        x = g * x_offsets[model]
        y = float(row["Bias flat - clean (pp)"])
        lo = float(row["CI low (pp)"])
        hi = float(row["CI high (pp)"])
        ax.errorbar(
            x, y, yerr=[[y - lo], [hi - y]], fmt="o", ms=8,
            color=colors[model], ecolor=colors[model], elinewidth=1.8,
            capsize=4, zorder=3,
            label=model,
        )
        dx, dy, ha = label_offsets[model]
        label = (
            f"{model} (grid {int(row['Grid size'])})\n"
            f"{y:+.2f} pp [{lo:+.2f}, {hi:+.2f}]"
        )
        ax.annotate(
            label, xy=(x, y), xytext=(dx, dy), textcoords="offset points",
            ha=ha, va="center", fontsize=8.5, color=colors[model],
            arrowprops=dict(arrowstyle="-", color=colors[model], lw=0.8),
        )
    ax.axhline(0.0, color="black", lw=1.0, ls="--", zorder=1)
    ax.set_xscale("log")
    ticks = sorted({6, 7, 20, 48})
    ax.set_xticks(ticks)
    ax.set_xticklabels([str(t) for t in ticks])
    ax.set_xlim(4.7, 68.0)
    ax.set_ylim(-0.7, 7.4)
    ax.set_xlabel("Grid size (number of hyperparameter configs, log scale)")
    ax.set_ylabel("Selection bias: flat CV - clean nested (pp)")
    ax.set_title(
        "Selection bias vs grid size (10 partitions, paired bootstrap 95% CI)"
    )
    ax.grid(True, which="both", alpha=0.25, linestyle=":")
    ax.legend(loc="upper left", fontsize=8, frameon=False)
    fig.text(
        0.5, 0.012,
        "Bias = flat CV minus clean nested (P2); positive = flat protocol is "
        "optimistic. Clean nested refits preprocessing on every inner-train and "
        "selects on inner-validation, removing both selection bias and the "
        "preprocessing leak. Error bars: 10,000-resample paired partition "
        "bootstrap (fold noise only).",
        ha="center", va="bottom", fontsize=7.5, wrap=True,
    )
    fig.subplots_adjust(left=0.11, right=0.98, top=0.90, bottom=0.18)
    fig.savefig(GRID_FIG_PATH, dpi=200)
    plt.close(fig)
    print(f"  -> {GRID_FIG_PATH}")


# --------------------------------------------------- task 2: P2 ablation deltas
def run_ablation_deltas():
    p2 = pd.read_csv(P2_ABLATION_PATH).set_index("Model")
    clean = pd.read_csv(CLEAN_RESULTS_PATH).set_index("Model")
    arrs = {
        "Full": _arr(clean.loc["Quantum (C only)", "Per-seed means"]),
        "RY": _arr(p2.loc["Quantum RY-only (C only)", "per-seed P2"]),
        "Ent": _arr(p2.loc["Quantum Entangling-only (C only)", "per-seed P2"]),
        "RBF025": _arr(p2.loc["RBF C only gamma=0.25", "per-seed P2"]),
        "RBF130": _arr(clean.loc["RBF C only gamma=1.30", "Per-seed means"]),
    }
    for key, a in arrs.items():
        if a.shape != (len(SEEDS),):
            raise RuntimeError(f"{key}: expected 10 per-seed values")
        if not np.all(np.isfinite(a)):
            raise RuntimeError(f"{key}: non-finite per-seed values")

    mean = {k: float(v.mean()) for k, v in arrs.items()}
    sd = {k: float(v.std(ddof=0)) for k, v in arrs.items()}

    # (comparison, A key/label, B key/label, per-seed delta, unit, note)
    gap_full_ry = arrs["Full"] - arrs["RY"]
    gap_rbf = arrs["RBF130"] - arrs["RBF025"]
    specs = [
        (
            "Full - RY-only", "Full", "RY",
            arrs["Full"] - arrs["RY"],
            "% accuracy (Mean/SD); pp (Delta)",
            "Circuit ablation: Full quantum (RY + adjacent ZZ) minus "
            "RY-only under P2.",
        ),
        (
            "RBF gamma 0.25 -> 1.30", "RBF130", "RBF025",
            arrs["RBF130"] - arrs["RBF025"],
            "% accuracy (Mean/SD); pp (Delta)",
            "Bandwidth-only change in RBF C-only under P2 (C grid fixed).",
        ),
        (
            "Gap difference: (Full - RY-only) - (RBF 1.30 - RBF 0.25)",
            "Gap Full - RY-only", "Gap RBF 1.30 - RBF 0.25",
            gap_full_ry - gap_rbf,
            "pp (gap Mean/SD); pp (Delta)",
            "A and B are paired per-seed gaps in pp, not model accuracies; "
            "Delta is the difference between the two gaps.",
        ),
        (
            "Full - RBF gamma=1.30", "Full", "RBF130",
            arrs["Full"] - arrs["RBF130"],
            "% accuracy (Mean/SD); pp (Delta)",
            "Matched-bandwidth comparison under P2.",
        ),
        (
            "RY-only - RBF gamma=0.25", "RY", "RBF025",
            arrs["RY"] - arrs["RBF025"],
            "% accuracy (Mean/SD); pp (Delta)",
            "RY-only vs low-bandwidth RBF under P2.",
        ),
    ]

    def cell_mean(label):
        a = arrs.get(label)
        if a is not None:
            return _r(a.mean(), 2), _r(a.std(ddof=0), 2)
        if label == "Gap Full - RY-only":
            return _r(gap_full_ry.mean(), 2), _r(gap_full_ry.std(ddof=0), 2)
        if label == "Gap RBF 1.30 - RBF 0.25":
            return _r(gap_rbf.mean(), 2), _r(gap_rbf.std(ddof=0), 2)
        raise KeyError(label)

    rows = []
    for comp, a, b, d, unit, note in specs:
        st = _bootstrap_stats(d)
        ma, sda = cell_mean(a)
        mb, sdb = cell_mean(b)
        rows.append({
            "Comparison": comp,
            "A": a,
            "B": b,
            "Mean A": ma,
            "SD A": sda,
            "Mean B": mb,
            "SD B": sdb,
            "Delta (pp)": _r(st["mean"], 2),
            "SD of delta (pp)": _r(st["sd"], 2),
            "CI low (pp)": _r(st["lo"], 2),
            "CI high (pp)": _r(st["hi"], 2),
            "Seeds delta > 0": st["n_pos"],
            "Per-seed delta (pp)": _as_list_text(d, 2),
            "A/B unit": unit,
            "Note": note + " " + ABLATION_NOTE,
        })
        print(f"  {comp:64s} {st['mean']:+6.2f} [{st['lo']:+6.2f}, "
              f"{st['hi']:+6.2f}]  seeds+={st['n_pos']}/10")
    df = pd.DataFrame(rows)
    df.to_csv(ABLATION_PATH, index=False)
    return df, {"mean": mean, "sd": sd, "arrs": arrs}


# ------------------------------------------------------- task 3: CKA same gamma
def summarize_cka():
    cka = pd.read_csv(CKA_GAMMA_PATH)
    hsic = pd.read_csv(HSIC_PATH)
    q = cka[cka["Kernel"] == "Quantum adjacent ZZ"]
    if len(q) != 1:
        raise RuntimeError("expected exactly one Quantum adjacent ZZ row")
    q = q.iloc[0]
    rbf = cka[cka["Kernel"] == "RBF"].copy()
    r_at = rbf[(rbf["gamma"] - MATCHED_GAMMA).abs() < 1e-9]
    if len(r_at) != 1:
        raise RuntimeError("expected one RBF gamma=1.30 row in cka_gamma_labels")
    r_at = r_at.iloc[0]

    hq = hsic[(hsic["Kernel"] == "Quantum adjacent ZZ")
              & (hsic["Section"] == "gamma curve")]
    hr = hsic[(hsic["Kernel"] == "RBF")
              & (hsic["Section"] == "gamma curve")
              & ((hsic["gamma"] - MATCHED_GAMMA).abs() < 1e-9)]
    if len(hq) != 1 or len(hr) != 1:
        raise RuntimeError("debiased HSIC rows for quantum / RBF 1.30 missing")

    env = {}
    for label, col in [
        ("raw", "CKA vs yyT"),
        ("excess", "CKA excess"),
        ("hsic", "Debiased HSIC"),
    ]:
        vals = rbf[col].astype(float)
        qval = float(q[col])
        n_ge = int((vals >= qval).sum())
        max_val = float(vals.max())
        at_gamma = float(rbf.loc[vals.idxmax(), "gamma"])
        env[label] = {"n_ge": n_ge, "n": len(rbf), "max": max_val,
                      "at_gamma": at_gamma}
    out = {
        "q": {
            "raw": float(q["CKA vs yyT"]),
            "null": float(q["CKA null (closed form)"]),
            "excess": float(q["CKA excess"]),
            "hsic": float(hq.iloc[0]["Debiased HSIC (Song et al. 2012)"]),
        },
        "r": {
            "raw": float(r_at["CKA vs yyT"]),
            "null": float(r_at["CKA null (closed form)"]),
            "excess": float(r_at["CKA excess"]),
            "hsic": float(hr.iloc[0]["Debiased HSIC (Song et al. 2012)"]),
        },
        "env": env,
        "note": str(q.get("Note", "")),
    }
    print("  CKA at gamma=1.30: "
          f"raw Q={out['q']['raw']:.4f} R={out['r']['raw']:.4f}; "
          f"excess Q={out['q']['excess']:.4f} R={out['r']['excess']:.4f}; "
          f"HSIC Q={out['q']['hsic']:.5f} R={out['r']['hsic']:.5f}")
    print(f"  RBF envelope (n={env['raw']['n']}): raw {env['raw']['n_ge']}, "
          f"excess {env['excess']['n_ge']}, HSIC {env['hsic']['n_ge']}")
    return out


# --------------------------------------------- task 4: preprocessing variants
class VariantPreprocessor:
    """Preprocessing variants used in the Step 5 drift ablation.

    Variants
    --------
    current
        StandardScaler -> PCA(6, seed 42) -> MinMaxScaler([0, pi]) per axis
        (delegates to preprocessing.Preprocessor so P2 reproduces clean_protocol).
    robust
        RobustScaler -> PCA(6) -> MinMaxScaler([0, pi]) per axis.
    quantile_normal
        QuantileTransformer(output_distribution="normal",
        n_quantiles=min(100, n_train), random_state=42) -> PCA(6) ->
        MinMaxScaler([0, pi]) per axis.  Normal output is used (Gaussianising
        the skewed positive sonar energies before PCA); uniform is not run.
    common_scale
        StandardScaler -> PCA(6) -> one global MinMax to [0, pi] using a single
        min and max over all PCs (not per-axis equalised).
    no_minmax
        StandardScaler -> PCA(6), no angle scaling.  RY and RZ accept any real
        angle, so the circuit remains valid; however the features are not
        confined to [0, pi], and RBF gamma=1.30 is no longer on the angular
        scale, so this is an optional sensitivity check.  Holdout/test values
        may lie outside the training range; this is allowed for RY/RZ but is
        reported as out-of-range drift.
    """

    def __init__(self, variant, n_components=config.N_QUBITS, alpha=1.0,
                 seed=config.RANDOM_STATE):
        if variant not in ("current", "robust", "quantile_normal",
                           "common_scale", "no_minmax"):
            raise ValueError(f"unknown preprocessing variant: {variant}")
        self.variant = variant
        self.n_components = n_components
        self.alpha = alpha
        self.seed = seed
        self._current = None
        self.scaler = None
        self.pca = None
        self.angle = None
        self.gmin = None
        self.gmax = None

    def fit(self, X_train_raw):
        X = np.asarray(X_train_raw, dtype=float)
        if self.variant == "current":
            self._current = Preprocessor(
                n_components=self.n_components, alpha=self.alpha,
                seed=self.seed).fit(X)
            return self
        if self.variant == "robust":
            self.scaler = RobustScaler().fit(X)
        elif self.variant in ("quantile_normal", "quantile_uniform"):
            nq = min(QUANTILE_N_QUANTILES, X.shape[0])
            dist = ("normal" if self.variant == "quantile_normal"
                    else "uniform")
            self.scaler = QuantileTransformer(
                n_quantiles=nq, output_distribution=dist,
                random_state=self.seed).fit(X)
        elif self.variant in ("common_scale", "no_minmax"):
            self.scaler = StandardScaler().fit(X)
        else:
            raise ValueError(self.variant)
        Z = self.scaler.transform(X)
        self.pca = PCA(n_components=self.n_components,
                       random_state=self.seed).fit(Z)
        P = self.pca.transform(Z)
        if self.variant in ("robust", "quantile_normal", "quantile_uniform"):
            self.angle = MinMaxScaler((0, self.alpha * np.pi)).fit(P)
        elif self.variant == "common_scale":
            self.gmin = float(P.min())
            self.gmax = float(P.max())
            if self.gmax - self.gmin <= 1e-15:
                raise RuntimeError("common_scale: degenerate PCA range")
        return self

    def transform(self, X_raw):
        if self.variant == "current":
            return self._current.transform(X_raw)
        X = np.asarray(X_raw, dtype=float)
        P = self.pca.transform(self.scaler.transform(X))
        if self.variant in ("robust", "quantile_normal", "quantile_uniform"):
            return self.angle.transform(P)
        if self.variant == "common_scale":
            return (P - self.gmin) / (self.gmax - self.gmin) * (self.alpha * np.pi)
        if self.variant == "no_minmax":
            return P
        raise ValueError(self.variant)

    def fit_transform(self, X_train_raw):
        return self.fit(X_train_raw).transform(X_train_raw)


def _inner_folds(y):
    inner = StratifiedKFold(config.INNER_SPLITS, shuffle=True,
                            random_state=config.INNER_SEED)
    return list(inner.split(np.zeros(len(y)), y))


def _select_quantum_variant(X_raw, y, variant):
    folds = _inner_folds(y)
    prepared = []
    for itr, iva in folds:
        prep = VariantPreprocessor(variant).fit(X_raw[itr])
        A = prep.transform(X_raw[itr])
        B = prep.transform(X_raw[iva])
        S_A = _states(A, feature_map)
        prepared.append((gram(S_A), gram(S_A, _states(B, feature_map)),
                         itr, iva))
    scores = np.zeros(len(config.QUANTUM_C_GRID))
    for j, c in enumerate(config.QUANTUM_C_GRID):
        for K_tr, K_va, itr, iva in prepared:
            pred = SVC(kernel="precomputed", C=c).fit(
                K_tr, y[itr]).predict(K_va)
            scores[j] += accuracy_score(y[iva], pred)
    best = int(np.argmax(scores))
    return {"C": float(config.QUANTUM_C_GRID[best])}, float(
        scores[best] / len(folds))


def _select_rbf_variant(X_raw, y, variant):
    folds = _inner_folds(y)
    prepared = []
    for itr, iva in folds:
        prep = VariantPreprocessor(variant).fit(X_raw[itr])
        A = prep.transform(X_raw[itr])
        B = prep.transform(X_raw[iva])
        prepared.append((A, B, itr, iva))
    c_grid = list(config.RBF_C_GRID)
    scores = np.zeros(len(c_grid))
    for j, c in enumerate(c_grid):
        for A, B, itr, iva in prepared:
            pred = SVC(kernel="rbf", C=float(c), gamma=MATCHED_GAMMA).fit(
                A, y[itr]).predict(B)
            scores[j] += accuracy_score(y[iva], pred)
    best = int(np.argmax(scores))
    return {"C": float(c_grid[best]), "gamma": MATCHED_GAMMA}, float(
        scores[best] / len(folds))


def _score_quantum_variant(X_raw, y, tr, va, params, variant):
    prep = VariantPreprocessor(variant).fit(X_raw[tr])
    A = prep.transform(X_raw[tr])
    B = prep.transform(X_raw[va])
    S_A = _states(A, feature_map)
    pred = SVC(kernel="precomputed", C=params["C"]).fit(
        gram(S_A), y[tr]).predict(gram(S_A, _states(B, feature_map)))
    return float(accuracy_score(y[va], pred) * 100.0), pred


def _score_rbf_variant(X_raw, y, tr, va, params, variant):
    prep = VariantPreprocessor(variant).fit(X_raw[tr])
    A = prep.transform(X_raw[tr])
    B = prep.transform(X_raw[va])
    pred = SVC(kernel="rbf", C=params["C"],
               gamma=params["gamma"]).fit(A, y[tr]).predict(B)
    return float(accuracy_score(y[va], pred) * 100.0), pred


def _run_variant_partition(X_raw, y, seed, variant, model):
    outer = StratifiedKFold(config.N_SPLITS, shuffle=True, random_state=seed)
    fold_accs, fold_sets, preds = [], [], []
    for fold, (tr, va) in enumerate(outer.split(X_raw, y)):
        X_in, y_in = X_raw[tr], y[tr]
        if model == "quantum":
            best, _ = _select_quantum_variant(X_in, y_in, variant)
            acc, pred = _score_quantum_variant(
                X_raw, y, tr, va, best, variant)
        elif model == "rbf":
            best, _ = _select_rbf_variant(X_in, y_in, variant)
            acc, pred = _score_rbf_variant(X_raw, y, tr, va, best, variant)
        else:
            raise ValueError(model)
        fold_accs.append(acc)
        fold_sets.append(tuple(np.sort(va).tolist()))
        preds.extend((int(idx), int(y[idx]), int(pred[i]))
                     for i, idx in enumerate(va))
    return fold_accs, fold_sets, preds


PREP_VARIANTS = ["current", "robust", "quantile_normal", "common_scale",
                 "no_minmax"]
PREP_MODELS = [("quantum", "Quantum (C only)"),
               ("rbf", "RBF C only gamma=1.30")]


def run_preprocessing_ablation():
    t_all = time.perf_counter()
    X, y = data.load_raw()
    split = data.make_split(X, y)
    Xr, yr = split.X_train_raw, split.y_train
    n = len(yr)
    print("  preprocessing ablation: "
          f"{len(PREP_VARIANTS)} variants x {len(PREP_MODELS)} models x "
          f"{len(SEEDS)} partitions; {n} train samples")

    per_seed = {}
    fold_signature = {}
    baseline_sig = None
    runtime = {}
    for variant in PREP_VARIANTS:
        t_variant = time.perf_counter()
        for model_key, model_label in PREP_MODELS:
            t_model = time.perf_counter()
            accs = []
            for seed in SEEDS:
                folds, fold_sets, preds = _run_variant_partition(
                    Xr, yr, seed, variant, model_key)
                if len(folds) != config.N_SPLITS:
                    raise RuntimeError(
                        f"{variant}/{model_label}/seed={seed}: "
                        f"{len(folds)} outer folds")
                idx = np.array([p[0] for p in preds], dtype=int)
                if len(idx) != n or not np.array_equal(np.sort(idx),
                                                       np.arange(n)):
                    raise RuntimeError(
                        f"{variant}/{model_label}/seed={seed}: "
                        "outer predictions incomplete or duplicated")
                for fold, sig in enumerate(fold_sets):
                    fold_signature[(variant, model_key, seed, fold)] = sig
                    if baseline_sig is None:
                        baseline_sig = sig
                    elif sig != baseline_sig:
                        # Compare against the same (seed, fold) baseline below.
                        pass
                accs.append(float(np.mean(folds)))
            arr = np.asarray(accs, dtype=float)
            if arr.shape != (len(SEEDS),) or not np.all(np.isfinite(arr)):
                raise RuntimeError(f"{variant}/{model_label}: bad per-seed array")
            per_seed[(variant, model_key)] = arr
            runtime[(variant, model_key)] = time.perf_counter() - t_model
            print(f"    {variant:17s} {model_label:24s} "
                  f"{arr.mean():6.2f} +/- {arr.std(ddof=0):4.2f} "
                  f"({runtime[(variant, model_key)]:.1f}s)", flush=True)
        runtime[(variant, "variant_total")] = time.perf_counter() - t_variant

    # Same folds across every variant/model: compare (seed, fold) signatures.
    for seed in SEEDS:
        for fold in range(config.N_SPLITS):
            sigs = {variant: fold_signature[(variant, model_key, seed, fold)]
                    for variant in PREP_VARIANTS
                    for model_key, _ in PREP_MODELS}
            if len(set(sigs.values())) != 1:
                raise RuntimeError(
                    f"outer fold differs across variants/models at seed={seed}, "
                    f"fold={fold}")
    print("  OK: same outer folds across all variants and models; "
          "10 partitions x 5 folds; no NaNs.")

    # The current variant must reproduce the clean nested P2 reference rows.
    clean = pd.read_csv(CLEAN_RESULTS_PATH).set_index("Model")
    checks = {}
    for model_key, model_label in PREP_MODELS:
        ref = _arr(clean.loc[model_label, "Per-seed means"])
        ours = per_seed[("current", model_key)]
        maxdiff = float(np.max(np.abs(ref - ours)))
        checks[model_key] = maxdiff
        if maxdiff > 0.011:
            raise RuntimeError(
                f"current variant does not reproduce clean protocol for "
                f"{model_label}: max per-seed diff {maxdiff:.4f} pp")
    print("  OK: current reproduces clean_protocol per-seed means; "
          f"max |diff| quantum={checks['quantum']:.4f} pp, "
          f"rbf={checks['rbf']:.4f} pp")

    # Build the table: per (variant, model) delta vs current, plus the
    # difference-in-differences of the Quantum - matched RBF gap.
    rows = []
    for variant in PREP_VARIANTS:
        for model_key, model_label in PREP_MODELS:
            arr = per_seed[(variant, model_key)]
            cur = per_seed[("current", model_key)]
            d = arr - cur
            st = _bootstrap_stats(d)
            if variant == "current":
                lo = hi = 0.0
                n_pos = 0
                d = np.zeros_like(arr)
            else:
                lo, hi, n_pos = st["lo"], st["hi"], st["n_pos"]
            rows.append({
                "Variant": variant,
                "Model": model_label,
                "Mean (%)": _r(arr.mean(), 2),
                "SD (%)": _r(arr.std(ddof=0), 2),
                "Delta vs current (pp)": _r(st["mean"] if variant != "current" else 0.0, 2),
                "CI low (pp)": _r(lo, 2),
                "CI high (pp)": _r(hi, 2),
                "Seeds delta > 0": n_pos,
                "Per-seed means (%)": _as_list_text(arr, 2),
                "Note": (
                    "P2 preprocessing ablation; fit preprocessing on inner-train "
                    "for selection and outer-train for scoring. Delta vs "
                    "current (pp); " + FOLD_NOISE_NOTE
                ),
            })
    df = pd.DataFrame(rows)
    df.to_csv(PREP_PATH, index=False)

    # Differential improvement (Quantum vs matched RBF), paired by partition.
    diff_rows = []
    for variant in PREP_VARIANTS:
        q = per_seed[(variant, "quantum")]
        r = per_seed[(variant, "rbf")]
        qcur = per_seed[("current", "quantum")]
        rcur = per_seed[("current", "rbf")]
        gap = q - r
        gap_cur = qcur - rcur
        did = gap - gap_cur
        st = _bootstrap_stats(did)
        dq = q - qcur
        dr = r - rcur
        diff_rows.append({
            "Variant": variant,
            "Q delta vs current (pp)": _r(dq.mean(), 2),
            "R delta vs current (pp)": _r(dr.mean(), 2),
            "Q-RBF gap (pp)": _r(gap.mean(), 2),
            "Q-RBF gap delta vs current (pp)": _r(st["mean"], 2),
            "CI low (pp)": _r(st["lo"], 2),
            "CI high (pp)": _r(st["hi"], 2),
            "Seeds diff-in-diff > 0": st["n_pos"],
        })
        print(f"    diff-in-diff {variant:17s} "
              f"{st['mean']:+6.2f} [{st['lo']:+6.2f}, {st['hi']:+6.2f}]  "
              f"seeds+={st['n_pos']}/10")

    total_runtime = time.perf_counter() - t_all
    return {
        "df": df,
        "diff_rows": diff_rows,
        "per_seed": per_seed,
        "runtime": runtime,
        "total_runtime": total_runtime,
        "checks": checks,
    }


# ------------------------------------------------------------------- summary
def _fmt_delta(d, lo, hi):
    return f"{d:+.2f} [{lo:+.2f}, {hi:+.2f}]"


def write_summary(grid_df, abl_df, abl_stats, cka, pre, static_runtime,
                  total_runtime):
    lines = []
    lines.append("# Step 5 diagnostics")
    lines.append("")
    lines.append(
        "All Step 5 diagnostics are **defined after the exploratory phase** "
        "and are not pre-registered. They use only the 145 training samples; "
        "the 63-sample holdout is never used. P1 denotes preprocessing fit "
        "once on outer-train and reused for inner selection; P2 denotes the "
        "clean nested protocol, with preprocessing refit on every inner-train "
        "for selection and refit on outer-train for the outer score. "
    )
    lines.append(
        "Unless stated otherwise, intervals are paired percentile bootstrap 95% "
        f"CIs over the 10 partition means ({N_BOOT:,} resamples, seed "
        f"{BOOTSTRAP_SEED}). They describe partition/fold-split noise only, "
        "not data-sampling uncertainty over the 145 samples, and are not a "
        "substitute for the pooled H11 bootstrap. SDs are population SDs "
        "across the 10 partition means."
    )
    lines.append("")

    # 1. grid bias
    lines.append("## 1. Selection bias vs grid size")
    lines.append("")
    lines.append(
        "Source: `results/flat_repeats_clean_summary.csv` and "
        "`results/clean_protocol_results.csv`. Bias = flat CV - clean nested "
        "(P2), paired by partition. A positive value means the flat protocol is "
        "optimistic. Clean nested refits preprocessing on every inner-train and "
        "selects hyperparameters on inner-validation, removing both selection "
        "bias and the preprocessing leak of the flat protocol. "
        "Table: `results/grid_bias.csv`; figure: "
        "`results/fig_selection_bias_grid.png`."
    )
    lines.append("")
    lines.append("| Model | Grid size | Flat CV mean (%) | Clean nested mean (%) | "
                 "Bias (pp) | 95% CI (pp) | Seeds bias > 0 |")
    lines.append("|---|---:|---:|---:|---:|---|---:|")
    for _, r in grid_df.iterrows():
        lines.append(
            f"| {r['Model']} | {int(r['Grid size'])} | "
            f"{r['Flat CV mean (%)']:.2f} | {r['Clean nested mean (%)']:.2f} | "
            f"{r['Bias flat - clean (pp)']:+.2f} | "
            f"[{r['CI low (pp)']:+.2f}, {r['CI high (pp)']:+.2f}] | "
            f"{int(r['Seeds bias > 0'])}/10 |"
        )
    lines.append("")
    lines.append(
        "The flat protocol is optimistic for every model; the bias is small "
        "for the fixed-bandwidth / C-only models with 6-7 configs (about +1.0 "
        "to +1.2 pp), larger for Polynomial (20 configs, +3.17 pp) and largest "
        "for RBF tuned (48 configs, +5.11 pp). The figure is a dot plot with "
        "CI error bars and point annotations, not bars with a truncated y-axis."
    )
    lines.append("")

    # 2. ablation
    lines.append("## 2. Ablation numbers under P2")
    lines.append("")
    lines.append(
        "P2 means over 10 partitions (seeds 42..51). Source rows: "
        "`results/clean_protocol_results.csv` (Full quantum, RBF gamma=1.30) and "
        "`results/p2_6pc_ablation.csv` (RY-only, Entangling-only, RBF "
        "gamma=0.25). Table: `results/ablation_p2_deltas.csv`."
    )
    lines.append("")
    lines.append("| Model (P2) | Mean (%) | SD (%) |")
    lines.append("|---|---:|---:|")
    label_map = [
        ("Full quantum (C only)", "Full"),
        ("Quantum RY-only (C only)", "RY"),
        ("Quantum Entangling-only (C only)", "Ent"),
        ("RBF C only gamma=0.25", "RBF025"),
        ("RBF C only gamma=1.30", "RBF130"),
    ]
    for label, key in label_map:
        lines.append(f"| {label} | {abl_stats['mean'][key]:.2f} | "
                     f"{abl_stats['sd'][key]:.2f} |")
    lines.append("")
    lines.append("| Comparison | A | B | Delta (pp) | 95% CI (pp) | "
                 "Seeds delta > 0 |")
    lines.append("|---|---|---|---:|---|---:|")
    for _, r in abl_df.iterrows():
        lines.append(
            f"| {r['Comparison']} | {r['A']} | {r['B']} | "
            f"{r['Delta (pp)']:+.2f} | "
            f"[{r['CI low (pp)']:+.2f}, {r['CI high (pp)']:+.2f}] | "
            f"{int(r['Seeds delta > 0'])}/10 |"
        )
    lines.append("")
    # Pull exact rows for the interpretation.
    by_comp = {r["Comparison"]: r for _, r in abl_df.iterrows()}
    full_ry = by_comp["Full - RY-only"]
    bw = by_comp["RBF gamma 0.25 -> 1.30"]
    gapd = by_comp["Gap difference: (Full - RY-only) - (RBF 1.30 - RBF 0.25)"]
    full_rbf = by_comp["Full - RBF gamma=1.30"]
    ry_rbf = by_comp["RY-only - RBF gamma=0.25"]
    lines.append(
        f"- Full - RY-only = {full_ry['Delta (pp)']:+.2f} pp "
        f"(95% CI [{full_ry['CI low (pp)']:+.2f}, "
        f"{full_ry['CI high (pp)']:+.2f}], "
        f"{int(full_ry['Seeds delta > 0'])}/10 positive)."
    )
    lines.append(
        f"- RBF gamma 0.25 -> 1.30 = {bw['Delta (pp)']:+.2f} pp "
        f"(95% CI [{bw['CI low (pp)']:+.2f}, {bw['CI high (pp)']:+.2f}], "
        f"{int(bw['Seeds delta > 0'])}/10 positive)."
    )
    lines.append(
        f"- Difference between the two gaps = {gapd['Delta (pp)']:+.2f} pp "
        f"(95% CI [{gapd['CI low (pp)']:+.2f}, {gapd['CI high (pp)']:+.2f}], "
        f"{int(gapd['Seeds delta > 0'])}/10 positive). The two gaps are not "
        "equal: the bandwidth-only change is significantly larger than the "
        "Full - RY-only circuit gap at this noise level."
    )
    lines.append(
        f"- Full - RBF gamma=1.30 = {full_rbf['Delta (pp)']:+.2f} pp "
        f"(95% CI [{full_rbf['CI low (pp)']:+.2f}, "
        f"{full_rbf['CI high (pp)']:+.2f}], "
        f"{int(full_rbf['Seeds delta > 0'])}/10 positive). Matched RBF is "
        "above Full quantum under P2."
    )
    lines.append(
        f"- RY-only - RBF gamma=0.25 = {ry_rbf['Delta (pp)']:+.2f} pp "
        f"(95% CI [{ry_rbf['CI low (pp)']:+.2f}, "
        f"{ry_rbf['CI high (pp)']:+.2f}], "
        f"{int(ry_rbf['Seeds delta > 0'])}/10 positive); unresolved because the "
        "CI includes 0."
    )
    lines.append(
        "**Claim check ('the gap is exactly bandwidth'): not supported.** The "
        f"bandwidth-only contrast is {bw['Delta (pp)']:+.2f} pp while the "
        f"Full - RY-only circuit contrast is {full_ry['Delta (pp)']:+.2f} pp; "
        f"their difference is {gapd['Delta (pp)']:+.2f} pp with 95% CI "
        f"[{gapd['CI low (pp)']:+.2f}, {gapd['CI high (pp)']:+.2f}], which "
        "excludes 0. Reporting the actual numbers and CIs, the bandwidth change "
        "is more than twice the circuit ablation of Full vs RY-only, and the "
        f"matched-bandwidth contrast Full - RBF gamma=1.30 is "
        f"{full_rbf['Delta (pp)']:+.2f} pp (CI "
        f"[{full_rbf['CI low (pp)']:+.2f}, "
        f"{full_rbf['CI high (pp)']:+.2f}]). These partition-bootstrap CIs "
        "measure fold-split noise; the pooled H11 data-sampling bootstrap for "
        "Full - matched RBF is [-4.69, +0.28] and answers a different "
        "uncertainty question."
    )
    lines.append("")

    # 3. CKA
    lines.append("## 3. CKA at the same bandwidth")
    lines.append(
        f"Existing artifacts only; no new CKA run. Quantum adjacent ZZ vs RBF "
        f"at gamma={MATCHED_GAMMA:.2f} (the CKA-matched bandwidth). Source: "
        "`results/cka_gamma_labels.csv` and `results/debiased_hsic_labels.csv`."
    )
    lines.append("")
    lines.append("| Metric | Quantum adjacent ZZ | RBF gamma=1.30 | "
                 "Difference (Q - RBF) | RBF envelope: # gamma >= Q | "
                 "RBF envelope max (gamma) |")
    lines.append("|---|---:|---:|---:|---:|---:|")
    q, r, env = cka["q"], cka["r"], cka["env"]
    lines.append(
        f"| Raw CKA vs yyT | {q['raw']:.4f} | {r['raw']:.4f} | "
        f"{q['raw'] - r['raw']:+.4f} | {env['raw']['n_ge']}/{env['raw']['n']} | "
        f"{env['raw']['max']:.4f} (gamma={env['raw']['at_gamma']:.4f}) |"
    )
    lines.append(
        f"| CKA excess over closed-form null | {q['excess']:.4f} | "
        f"{r['excess']:.4f} | {q['excess'] - r['excess']:+.4f} | "
        f"{env['excess']['n_ge']}/{env['excess']['n']} | "
        f"{env['excess']['max']:.4f} "
        f"(gamma={env['excess']['at_gamma']:.4f}) |"
    )
    lines.append(
        f"| Debiased HSIC | {q['hsic']:.5f} | {r['hsic']:.5f} | "
        f"{q['hsic'] - r['hsic']:+.5f} | "
        f"{env['hsic']['n_ge']}/{env['hsic']['n']} | "
        f"{env['hsic']['max']:.5f} (gamma={env['hsic']['at_gamma']:.4f}) |"
    )
    lines.append("")
    lines.append(
        f"At gamma={MATCHED_GAMMA:.2f} the closed-form CKA null is "
        f"{q['null']:.4f} for quantum and {r['null']:.4f} for RBF; both "
        "kernels have rank 145, but the null depends on the kernel spectrum, "
        "so excess can rank differently from raw CKA. The 209-gamma RBF "
        "envelope is the full grid in `cka_gamma_labels.csv`."
    )
    lines.append("")
    lines.append(
        "**Interpretation.** At the same bandwidth the 0.1572 vs 0.1321 "
        "difference is real and not an artifact of mismatched bandwidth: "
        f"quantum is higher on raw CKA by {q['raw'] - r['raw']:+.4f}, on "
        f"null-corrected excess by {q['excess'] - r['excess']:+.4f}, and on "
        f"debiased HSIC by {q['hsic'] - r['hsic']:+.5f}. The envelope shows the "
        f"limit of that statement: over all 209 RBF gammas, RBF raw CKA never "
        f"reaches quantum ({env['raw']['n_ge']}/209; max "
        f"{env['raw']['max']:.4f} at gamma={env['raw']['at_gamma']:.4f}, still "
        f"below {q['raw']:.4f}), but RBF excess exceeds quantum at "
        f"{env['excess']['n_ge']}/209 gammas (max {env['excess']['max']:.4f} "
        f"at gamma={env['excess']['at_gamma']:.4f} vs {q['excess']:.4f}) and "
        f"RBF HSIC exceeds quantum at {env['hsic']['n_ge']}/209 gammas (max "
        f"{env['hsic']['max']:.5f} at gamma={env['hsic']['at_gamma']:.4f} vs "
        f"{q['hsic']:.5f}). Thus quantum's alignment advantage at the matched "
        "bandwidth is modest and metric-dependent; bandwidth tuning can "
        "overturn the excess/HSIC ordering at some other gammas, while the raw "
        "CKA ordering is not overturned anywhere in this 209-gamma grid. "
        "Neither 'the difference is only bandwidth' nor 'quantum is always "
        "better aligned' is supported."
    )
    lines.append("")

    # 4. preprocessing
    lines.append("## 4. Preprocessing drift ablation")
    lines.append("")
    lines.append(
        "P2 on 10 partitions (outer seeds 42..51, inner 5-fold seed 7) for "
        "Quantum C-only (C grid 6 values) and matched RBF C-only gamma=1.30 "
        "(C grid 6 values). Preprocessing is fit on inner-train for selection "
        "and on outer-train for scoring. Variants:"
    )
    lines.append("")
    lines.append(
        "- `current`: StandardScaler -> PCA(6) -> MinMax[0, pi] per axis "
        "(preprocessing.Preprocessor; reproduces clean_protocol P2 rows)."
    )
    lines.append(
        "- `robust`: RobustScaler -> PCA(6) -> MinMax[0, pi] per axis."
    )
    lines.append(
        "- `quantile_normal`: QuantileTransformer(output_distribution='normal', "
        "n_quantiles=min(100, n_train), random_state=42) -> PCA(6) -> "
        "MinMax[0, pi] per axis. Normal output is documented as the quantile "
        "choice; uniform is not run."
    )
    lines.append(
        "- `common_scale`: StandardScaler -> PCA(6) -> one global MinMax to "
        "[0, pi] using a single min/max over all PCs (PCs are not per-axis "
        "equalised)."
    )
    lines.append(
        "- `no_minmax` (optional): StandardScaler -> PCA(6), no angle scaling. "
        "RY(theta) is periodic on R (2*pi) and RZ(x_i x_j) is defined for any "
        "real angles, so the circuit remains valid; however features are not "
        "confined to [0, pi] and RBF gamma=1.30 is no longer on the angular "
        "scale, so read as a sensitivity check, not a like-for-like bandwidth "
        "match."
    )
    lines.append("")
    lines.append("Table: `results/preprocessing_ablation.csv`.")
    lines.append("")
    lines.append("| Variant | Model | Mean (%) | SD (%) | "
                 "Delta vs current (pp) | 95% CI (pp) |")
    lines.append("|---|---|---:|---:|---:|---|")
    for _, r in pre["df"].iterrows():
        lines.append(
            f"| {r['Variant']} | {r['Model']} | {r['Mean (%)']:.2f} | "
            f"{r['SD (%)']:.2f} | {r['Delta vs current (pp)']:+.2f} | "
            f"[{r['CI low (pp)']:+.2f}, {r['CI high (pp)']:+.2f}] |"
        )
    lines.append("")
    lines.append("**Does Quantum improve more than matched RBF?**")
    lines.append("")
    lines.append("| Variant | Q delta vs current (pp) | R delta vs current (pp) | "
                 "Q-RBF gap (pp) | Diff-in-diff (Q - RBF) (pp) | 95% CI (pp) |")
    lines.append("|---|---:|---:|---:|---:|---|")
    for r in pre["diff_rows"]:
        lines.append(
            f"| {r['Variant']} | {r['Q delta vs current (pp)']:+.2f} | "
            f"{r['R delta vs current (pp)']:+.2f} | {r['Q-RBF gap (pp)']:+.2f} | "
            f"{r['Q-RBF gap delta vs current (pp)']:+.2f} | "
            f"[{r['CI low (pp)']:+.2f}, {r['CI high (pp)']:+.2f}] |"
        )
    lines.append("")
    # Verdict logic from the diff-in-diff CIs, distinguishing an actual
    # improvement over current from a smaller degradation.
    non_cur = [r for r in pre["diff_rows"] if r["Variant"] != "current"]
    q_improves = [r for r in non_cur
                  if r["Q delta vs current (pp)"] > 0 and r["CI low (pp)"] > 0]
    r_improves = [r for r in non_cur
                  if r["R delta vs current (pp)"] > 0 and r["CI high (pp)"] < 0]
    q_degrades_less = [r for r in non_cur
                       if r["CI low (pp)"] > 0
                       and r["Q delta vs current (pp)"] <= 0]
    r_degrades_less = [r for r in non_cur
                       if r["CI high (pp)"] < 0
                       and r["R delta vs current (pp)"] <= 0]
    if q_improves or r_improves:
        if q_improves:
            detail = "; ".join(
                f"{r['Variant']} Q delta "
                f"{r['Q delta vs current (pp)']:+.2f} pp, diff-in-diff "
                f"{r['Q-RBF gap delta vs current (pp)']:+.2f} pp "
                f"[{r['CI low (pp)']:+.2f}, {r['CI high (pp)']:+.2f}]"
                for r in q_improves
            )
            lines.append(
                "**Recorded (improvement):** Quantum improves over current and "
                "improves more than matched RBF for: " + detail + ". The "
                "preprocessing-drift claim is supported only for these variants "
                "and only at partition/fold-noise resolution."
            )
        if r_improves:
            detail = "; ".join(
                f"{r['Variant']} R delta "
                f"{r['R delta vs current (pp)']:+.2f} pp, diff-in-diff "
                f"{r['Q-RBF gap delta vs current (pp)']:+.2f} pp "
                f"[{r['CI low (pp)']:+.2f}, {r['CI high (pp)']:+.2f}]"
                for r in r_improves
            )
            lines.append(
                "**Recorded (matched RBF improvement):** matched RBF improves "
                "over current and more than Quantum for: " + detail + "."
            )
    else:
        lines.append(
            "**No tested variant improves either model over current, and none "
            "shows a resolved improvement for Quantum over matched RBF.**"
        )
        lines.append(
            "- Quantum delta vs current: all non-current variants are <= 0 "
            "(best is common_scale, unresolved). Matched RBF delta vs current: "
            "all non-current variants are < 0. Thus no variant qualifies as an "
            "improvement for either model."
        )
        if q_degrades_less or r_degrades_less:
            parts = []
            for r in q_degrades_less:
                parts.append(
                    f"{r['Variant']}: Quantum degrades less, Q delta "
                    f"{r['Q delta vs current (pp)']:+.2f} pp vs R delta "
                    f"{r['R delta vs current (pp)']:+.2f} pp, diff-in-diff "
                    f"{r['Q-RBF gap delta vs current (pp)']:+.2f} pp "
                    f"[{r['CI low (pp)']:+.2f}, {r['CI high (pp)']:+.2f}]"
                )
            for r in r_degrades_less:
                parts.append(
                    f"{r['Variant']}: matched RBF degrades less, Q delta "
                    f"{r['Q delta vs current (pp)']:+.2f} pp vs R delta "
                    f"{r['R delta vs current (pp)']:+.2f} pp, diff-in-diff "
                    f"{r['Q-RBF gap delta vs current (pp)']:+.2f} pp "
                    f"[{r['CI low (pp)']:+.2f}, {r['CI high (pp)']:+.2f}]"
                )
            lines.append(
                "- The only resolved differential is a relative degradation, "
                "not an improvement: " + "; ".join(parts) + ". In particular "
                "no_minmax lowers both models by a large margin, so its "
                "relative ranking does not support a preprocessing-drift "
                "bottleneck."
            )
        lines.append("")
        lines.append(
            "**Verdict / recommendation:** the preprocessing variants do not "
            "provide evidence that preprocessing drift is the bottleneck for "
            "the quantum model. Explicitly drop the claim that preprocessing "
            "drift is the bottleneck (or mark it an untested hypothesis); do "
            "not claim drift as a cause without this evidence. Matched RBF "
            "remains above Quantum in current, robust, quantile_normal and "
            "common_scale; only the degraded no_minmax variant flips the "
            "ordering, at much lower absolute accuracy."
        )
    lines.append("")
    lines.append(
        "Verification: 10 partitions per cell x 5 outer folds; no NaN in the "
        "table or per-seed arrays; outer validation sample sets are identical "
        "across all variants and both models for every (seed, fold); the "
        "`current` rows reproduce clean_protocol P2 per-seed means "
        f"(max |diff| quantum {pre['checks']['quantum']:.4f} pp, RBF "
        f"{pre['checks']['rbf']:.4f} pp). Runtime for the preprocessing "
        f"ablation: {pre['total_runtime']:.1f} s (variant totals: "
        + ", ".join(f"{v} {pre['runtime'][(v, 'variant_total')]:.1f} s"
                    for v in PREP_VARIANTS)
        + ")."
    )
    lines.append("")
    lines.append(
        f"Total module runtime in this run: {total_runtime:.1f} s "
        f"(static sections {static_runtime:.1f} s, preprocessing ablation "
        f"{pre['total_runtime']:.1f} s)."
    )
    lines.append("")
    SUMMARY_PATH.write_text("\n".join(lines), encoding="utf-8")
    print(f"  -> {SUMMARY_PATH}")


# ----------------------------------------------------------------------- main
def main():
    parser = argparse.ArgumentParser(description="Step 5 diagnostics.")
    parser.add_argument("--stage", choices=["all", "static", "ablation"],
                        default="all",
                        help="static = tasks 1-3; ablation = task 4; all = both")
    args = parser.parse_args()
    t0 = time.perf_counter()
    print(config.SEP)
    print("  STEP 5 DIAGNOSTICS (defined after the exploratory phase)")
    print(config.SEP)

    if args.stage == "static":
        t_static = time.perf_counter()
        print("  TASK 1: selection bias vs grid size")
        grid_df = run_grid_bias()
        print("  TASK 2: ablation deltas under P2")
        abl_df, abl_stats = run_ablation_deltas()
        print("  TASK 3: CKA at the same bandwidth")
        cka = summarize_cka()
        print(f"  static runtime: {time.perf_counter() - t_static:.1f} s")
        return

    if args.stage == "ablation":
        t_static = time.perf_counter()
        grid_df = run_grid_bias()
        abl_df, abl_stats = run_ablation_deltas()
        cka = summarize_cka()
        static_runtime = time.perf_counter() - t_static
        pre = run_preprocessing_ablation()
        total_runtime = time.perf_counter() - t0
        write_summary(grid_df, abl_df, abl_stats, cka, pre,
                      static_runtime, total_runtime)
        print(f"  TOTAL runtime: {total_runtime:.1f} s")
        return

    t_static = time.perf_counter()
    print("  TASK 1: selection bias vs grid size")
    grid_df = run_grid_bias()
    print("  TASK 2: ablation deltas under P2")
    abl_df, abl_stats = run_ablation_deltas()
    print("  TASK 3: CKA at the same bandwidth")
    cka = summarize_cka()
    static_runtime = time.perf_counter() - t_static

    print("  TASK 4: preprocessing drift ablation")
    pre = run_preprocessing_ablation()
    total_runtime = time.perf_counter() - t0
    write_summary(grid_df, abl_df, abl_stats, cka, pre,
                  static_runtime, total_runtime)
    print(f"  TOTAL runtime: {total_runtime:.1f} s")
    print(config.SEP)


if __name__ == "__main__":
    main()
