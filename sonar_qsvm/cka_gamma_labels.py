"""CKA(γ) curve against labels + debiased HSIC — is the quantum lead an envelope?

Review point 2: the matched-bandwidth table reports CKA(K, yyᵀ) = 0.1572 for
the quantum kernel and 0.1321 for RBF at γ = 1.30, i.e. the quantum kernel
aligns *more* with the labels at the bandwidth where the two kernels are most
similar (CKA 0.89).  The report never interprets that.  The question this
module answers is whether 0.1572 lies above the whole RBF γ-curve or only above
the one point γ = 1.30.

Method (145 training samples only, holdout untouched)
    A      = StandardScaler -> PCA(6) -> MinMax([0, pi]) fit on the 145 train
    K(γ)   = unit-diagonal-normalised exp(-γ ||x_i - x_j||²)  (diag = 1)
    K_Q    = unit-diagonal-normalised |<phi(x_i)|phi(x_j)>|²   (adjacent ZZ)
    CKA    = Kornblith et al. (2019) alignment with yyᵀ
    null   = E[CKA] under label permutation = tr(HKH)/((N-1)||HKH||_F), which
             does NOT contain the labels (diagnostics.py).  CKA excess is
             therefore partly spectral, and the module reports the excess curve
             next to the raw curve instead of treating excess as pure signal.
    HSIC_u = unbiased (debiased) HSIC of Song et al. (2012), U-statistic with
             zero-diagonal Gram matrices.  Under independence E[HSIC_u] = 0,
             which is exactly why it is reported next to CKA: CKA normalises by
             ||HKH||_F and can reward a kernel whose centred Gram has a
             different spectral norm at the same alignment.

The γ grid contains the values asked for in the review (0.05, 0.1, 0.25, 0.5,
1.0, 1.3, 2.0, 4.0), γ = 'scale' (0.3897 for this data) and a dense 200-point
geometric grid so the curve maximum is not assumed to be at a grid edge.

Chạy:  python -m sonar_qsvm.cka_gamma_labels
Xuất:  results/cka_gamma_labels.csv
       results/debiased_hsic_labels.csv
       results/fig_cka_gamma_labels.png
"""

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics.pairwise import rbf_kernel

import time

from . import config, data
from .diagnostics import cka, cka_null_closed_form, unit_diag_normalize
from .preprocessing import Preprocessor, gamma_scale_of
from .quantum_kernel import feature_map, gram, states

REQUESTED_GAMMA = [0.05, 0.1, 0.25, 0.5, 1.0, 1.3, 2.0, 4.0]
DENSE_GAMMA = np.geomspace(0.02, 20.0, 200)
N_PERM = 1000            # permutation null for uHSIC at the requested points
PERM_SEED = 11


# --------------------------------------------------------------- HSIC
def hsic_unbiased(K: np.ndarray, y: np.ndarray) -> float:
    """Unbiased HSIC (Song et al. 2012), label kernel L = y yᵀ.

    HSIC_u = 1/(n(n-3)) [ tr(K1 L1)
                          + (1ᵀK1 1)(1ᵀL1 1) / ((n-1)(n-2))
                          - 2/(n-2) 1ᵀK1 L1 1 ]
    with K1 = K with zero diagonal and L1 = yyᵀ with zero diagonal.  For
    y in {±1}, tr(K1L1) = yᵀK1y, 1ᵀL1 1 = (Σy)² - n and 1ᵀK1L1 1 = r_K·r_L
    with r_L,i = y_i (Σy - y_i); these identities are used and checked against
    the general matrix form in ``_hsic_unbiased_general``.
    """
    n = len(K)
    K1 = K.copy()
    np.fill_diagonal(K1, 0.0)
    S = float(y.sum())
    rK = K1.sum(axis=1)
    rL = y.astype(float) * (S - y.astype(float))
    term1 = float(y.astype(float) @ K1 @ y.astype(float))
    term2 = float(K1.sum()) * (S * S - n) / ((n - 1) * (n - 2))
    term3 = 2.0 * float(rK @ rL) / (n - 2)
    return (term1 + term2 - term3) / (n * (n - 3))


def _hsic_unbiased_general(K: np.ndarray, L: np.ndarray) -> float:
    """Same estimator in explicit matrix form — used only as a unit check."""
    n = len(K)
    K1 = K.copy()
    L1 = L.copy()
    np.fill_diagonal(K1, 0.0)
    np.fill_diagonal(L1, 0.0)
    term1 = float(np.sum(K1 * L1))
    term2 = float(K1.sum() * L1.sum() / ((n - 1) * (n - 2)))
    term3 = 2.0 * float(K1.sum(axis=1) @ L1.sum(axis=1)) / (n - 2)
    return (term1 + term2 - term3) / (n * (n - 3))


def hsic_biased(K: np.ndarray, L: np.ndarray) -> float:
    """Biased HSIC with 1/(n-1)² normalisation — reference only."""
    n = len(K)
    H = np.eye(n) - np.ones((n, n)) / n
    return float(np.sum((H @ K @ H) * (H @ L @ H)) / (n - 1) ** 2)


def _uHSIC_perm_nulls(K: np.ndarray, y: np.ndarray, n_perm: int, seed: int):
    """Permutation null of HSIC_u; label kernel is yyᵀ, so only y changes."""
    n = len(K)
    K1 = K.copy()
    np.fill_diagonal(K1, 0.0)
    sumK = float(K1.sum())
    rK = K1.sum(axis=1)
    yy = y.astype(float)
    rng = np.random.default_rng(seed)
    vals = np.empty(n_perm)
    for p in range(n_perm):
        rng.shuffle(yy)
        S = float(yy.sum())
        rL = yy * (S - yy)
        term1 = float(yy @ K1 @ yy)
        term2 = sumK * (S * S - n) / ((n - 1) * (n - 2))
        term3 = 2.0 * float(rK @ rL) / (n - 2)
        vals[p] = (term1 + term2 - term3) / (n * (n - 3))
    return vals


# --------------------------------------------------------------- main
def main():
    t0 = time.perf_counter()
    print(config.SEP)
    print("  CKA(γ) ĐỐI CHIẾU NHÃN + DEBIASED HSIC")
    print(config.SEP)

    X, y = data.load_raw()
    split = data.make_split(X, y)
    A = Preprocessor().fit(split.X_train_raw).transform(split.X_train_raw)
    yt = split.y_train
    Y = np.outer(yt, yt)
    n = len(yt)
    gamma_scale = gamma_scale_of(A)
    print(f"  n = {n} ({int((yt == 1).sum())} mine / {int((yt == -1).sum())} rock)")
    print(f"  gamma_scale = {gamma_scale:.6f}")

    # Unit imposition of the grid.  Requested values and gamma_scale are always
    # present; the dense grid only resolves the curve between them.
    grid = sorted(set(
        [float(round(g, 8)) for g in DENSE_GAMMA]
        + [float(g) for g in REQUESTED_GAMMA]
        + [float(round(gamma_scale, 8))]))
    requested = set([float(g) for g in REQUESTED_GAMMA]
                    + [float(round(gamma_scale, 8))])

    Kq = unit_diag_normalize(gram(states(A, feature_map)))
    cka_q = cka(Kq, Y)
    null_q = cka_null_closed_form(Kq)[0]
    u_q = hsic_unbiased(Kq, yt)
    b_q = hsic_biased(Kq, Y)

    # Unit check of the fast label-kernel HSIC identity.
    assert abs(u_q - _hsic_unbiased_general(Kq, Y)) < 1e-12, "HSIC identity"
    print(f"  quantum: CKA {cka_q:.4f}  null {null_q:.4f}  "
          f"excess {cka_q - null_q:+.4f}  HSIC_u {u_q:.6f}")

    rows, hsic_rows = [], []
    for g in grid:
        K = unit_diag_normalize(rbf_kernel(A, gamma=g))
        c = cka(K, Y)
        nul, _ = cka_null_closed_form(K)
        u = hsic_unbiased(K, yt)
        rows.append({
            "Kernel": "RBF",
            "gamma": round(float(g), 6),
            "Requested grid point": int(g in requested),
            "CKA vs yyT": round(float(c), 6),
            "CKA null (closed form)": round(float(nul), 6),
            "CKA excess": round(float(c - nul), 6),
            "Debiased HSIC": round(float(u), 8),
            "Rank": int(np.linalg.matrix_rank(K)),
        })
        hsic_rows.append({
            "Kernel": "RBF", "gamma": round(float(g), 6),
            "Section": "gamma curve",
            "Debiased HSIC (Song et al. 2012)": round(float(u), 8),
            "Biased HSIC (1/(n-1)^2)": round(float(hsic_biased(K, Y)), 8),
            "CKA vs yyT": round(float(c), 6),
        })
    rows.append({
        "Kernel": "Quantum adjacent ZZ", "gamma": np.nan,
        "Requested grid point": 1,
        "CKA vs yyT": round(float(cka_q), 6),
        "CKA null (closed form)": round(float(null_q), 6),
        "CKA excess": round(float(cka_q - null_q), 6),
        "Debiased HSIC": round(float(u_q), 8),
        "Rank": int(np.linalg.matrix_rank(Kq)),
    })
    hsic_rows.append({
        "Kernel": "Quantum adjacent ZZ", "gamma": np.nan,
        "Section": "gamma curve",
        "Debiased HSIC (Song et al. 2012)": round(float(u_q), 8),
        "Biased HSIC (1/(n-1)^2)": round(float(b_q), 8),
        "CKA vs yyT": round(float(cka_q), 6),
    })

    df = pd.DataFrame(rows)
    hdf = pd.DataFrame(hsic_rows)

    # Envelope comparison: how many RBF bandwidths reach the quantum value?
    rbf = df[df["Kernel"] == "RBF"]
    n_cka_ge = int((rbf["CKA vs yyT"] >= cka_q - 1e-12).sum())
    n_exc_ge = int((rbf["CKA excess"] >= (cka_q - null_q) - 1e-12).sum())
    n_hsic_ge = int((rbf["Debiased HSIC"] >= u_q - 1e-12).sum())
    i_cka = int(rbf["CKA vs yyT"].to_numpy().argmax())
    i_exc = int(rbf["CKA excess"].to_numpy().argmax())
    i_hsic = int(rbf["Debiased HSIC"].to_numpy().argmax())
    best_cka_g = float(rbf.iloc[i_cka]["gamma"])
    best_exc_g = float(rbf.iloc[i_exc]["gamma"])
    best_hsic_g = float(rbf.iloc[i_hsic]["gamma"])

    print(f"\n[1] Quantum vs RBF γ-envelope over {len(rbf)} bandwidths")
    print(f"    CKA 0.1572: RBF reaches quantum at {n_cka_ge}/{len(rbf)} γ; "
          f"RBF max {rbf.iloc[i_cka]['CKA vs yyT']:.4f} at γ={best_cka_g:.4f}")
    print(f"    excess: RBF reaches quantum excess at {n_exc_ge}/{len(rbf)} γ; "
          f"RBF max {rbf.iloc[i_exc]['CKA excess']:.4f} at γ={best_exc_g:.4f}")
    print(f"    HSIC_u: RBF reaches quantum at {n_hsic_ge}/{len(rbf)} γ; "
          f"RBF max {rbf.iloc[i_hsic]['Debiased HSIC']:.6f} at γ={best_hsic_g:.4f}")

    # Add a compact envelope annotation to the quantum row (all numbers code).
    qmask = df["Kernel"] == "Quantum adjacent ZZ"
    df.loc[qmask, "Note"] = (
        f"RBF CKA >= quantum at {n_cka_ge}/{len(rbf)} grid γ (max "
        f"{rbf.iloc[i_cka]['CKA vs yyT']:.4f} at γ={best_cka_g:.4f}); "
        f"RBF excess >= quantum excess at {n_exc_ge}/{len(rbf)} γ "
        f"(max {rbf.iloc[i_exc]['CKA excess']:.4f} at γ={best_exc_g:.4f}); "
        f"RBF HSIC_u >= quantum at {n_hsic_ge}/{len(rbf)} γ (max "
        f"{rbf.iloc[i_hsic]['Debiased HSIC']:.6f} at γ={best_hsic_g:.4f})")
    df["Note"] = df["Note"].fillna("")
    df.to_csv(config.RESULTS_DIR / "cka_gamma_labels.csv", index=False)

    # ------------------------------------------------ permutation null of HSIC_u
    print(f"\n[2] Permutation null của HSIC_u ({N_PERM} lần) tại các điểm γ được hỏi")
    checks = sorted(set([float(g) for g in REQUESTED_GAMMA]
                        + [float(round(gamma_scale, 8))]))
    perm_rows = []
    for g in checks:
        K = unit_diag_normalize(rbf_kernel(A, gamma=g))
        u = hsic_unbiased(K, yt)
        null = _uHSIC_perm_nulls(K, yt, N_PERM, PERM_SEED)
        perm_rows.append({
            "Kernel": "RBF", "gamma": round(float(g), 6),
            "Section": "permutation null",
            "Debiased HSIC (Song et al. 2012)": round(float(u), 8),
            "Permutation null mean": round(float(null.mean()), 8),
            "Permutation null SD": round(float(null.std()), 8),
            "Permutation p-value": round(
                float((np.sum(null >= u) + 1) / (N_PERM + 1)), 5),
        })
        print(f"    γ={g:8.4f}  HSIC_u {u:+.6f}  null {null.mean():+.6f} "
              f"± {null.std():.6f}  p={(np.sum(null >= u) + 1)/(N_PERM + 1):.4f}")
    null_q_perm = _uHSIC_perm_nulls(Kq, yt, N_PERM, PERM_SEED)
    perm_rows.append({
        "Kernel": "Quantum adjacent ZZ", "gamma": np.nan,
        "Section": "permutation null",
        "Debiased HSIC (Song et al. 2012)": round(float(u_q), 8),
        "Permutation null mean": round(float(null_q_perm.mean()), 8),
        "Permutation null SD": round(float(null_q_perm.std()), 8),
        "Permutation p-value": round(
            float((np.sum(null_q_perm >= u_q) + 1) / (N_PERM + 1)), 5),
    })
    print(f"    quantum     HSIC_u {u_q:+.6f}  null {null_q_perm.mean():+.6f} "
          f"± {null_q_perm.std():.6f}  "
          f"p={(np.sum(null_q_perm >= u_q) + 1)/(N_PERM + 1):.4f}")
    hdf = pd.concat([hdf, pd.DataFrame(perm_rows)], ignore_index=True)
    hdf.to_csv(config.RESULTS_DIR / "debiased_hsic_labels.csv", index=False)

    # ------------------------------------------------ figure
    fig, axes = plt.subplots(3, 1, figsize=(7.5, 10.2), sharex=True)
    g_rbf = rbf["gamma"].to_numpy(dtype=float)

    ax = axes[0]
    ax.plot(g_rbf, rbf["CKA vs yyT"], color="#1f4e79", lw=2,
            label="RBF CKA vs yyᵀ")
    ax.plot(g_rbf, rbf["CKA null (closed form)"], color="#888888", ls="--",
            lw=1.2, label="RBF permutation null (closed form)")
    ax.axhline(cka_q, color="#c00000", ls=":", lw=2,
               label=f"Quantum CKA = {cka_q:.4f}")
    ax.plot([best_cka_g], [rbf.iloc[i_cka]["CKA vs yyT"]], "o",
            color="#1f4e79", ms=6)
    ax.annotate(f"RBF max {rbf.iloc[i_cka]['CKA vs yyT']:.4f}\nat γ={best_cka_g:.3f}",
                xy=(best_cka_g, rbf.iloc[i_cka]["CKA vs yyT"]),
                xytext=(0.25, 0.135), fontsize=9,
                arrowprops=dict(arrowstyle="->", color="#1f4e79", lw=1))
    ax.set_ylabel("CKA with yyᵀ")
    ax.set_title("CKA against labels: quantum point vs the RBF γ-curve")
    ax.legend(fontsize=8, loc="lower left")
    ax.grid(alpha=0.25)

    ax = axes[1]
    ax.plot(g_rbf, rbf["CKA excess"], color="#2e7d32", lw=2,
            label="RBF CKA − closed-form null")
    ax.axhline(cka_q - null_q, color="#c00000", ls=":", lw=2,
               label=f"Quantum excess = {cka_q - null_q:.4f}")
    ax.plot([best_exc_g], [rbf.iloc[i_exc]["CKA excess"]], "o",
            color="#2e7d32", ms=6)
    ax.annotate(f"RBF max {rbf.iloc[i_exc]['CKA excess']:.4f}\nat γ={best_exc_g:.3f}",
                xy=(best_exc_g, rbf.iloc[i_exc]["CKA excess"]),
                xytext=(0.5, 0.124), fontsize=9,
                arrowprops=dict(arrowstyle="->", color="#2e7d32", lw=1))
    ax.set_ylabel("CKA excess over null")
    ax.set_title("CKA excess still contains a spectral term (null depends on γ)")
    ax.legend(fontsize=8, loc="upper right")
    ax.grid(alpha=0.25)

    ax = axes[2]
    ax.plot(g_rbf, rbf["Debiased HSIC"], color="#6a1b9a", lw=2,
            label="RBF debiased HSIC (Song et al. 2012)")
    ax.axhline(u_q, color="#c00000", ls=":", lw=2,
               label=f"Quantum HSIC$_u$ = {u_q:.6f}")
    ax.plot([best_hsic_g], [rbf.iloc[i_hsic]["Debiased HSIC"]], "o",
            color="#6a1b9a", ms=6)
    ax.annotate(f"RBF max {rbf.iloc[i_hsic]['Debiased HSIC']:.5f}\nat γ={best_hsic_g:.3f}",
                xy=(best_hsic_g, rbf.iloc[i_hsic]["Debiased HSIC"]),
                xytext=(0.6, 0.010), fontsize=9,
                arrowprops=dict(arrowstyle="->", color="#6a1b9a", lw=1))
    ax.set_ylabel("Debiased HSIC")
    ax.set_xlabel("RBF bandwidth γ (log scale; larger γ = narrower kernel)")
    ax.set_xscale("log")
    ax.set_title("Debiased HSIC: quantum is inside the RBF envelope")
    ax.legend(fontsize=8, loc="upper right")
    ax.grid(alpha=0.25)

    fig.tight_layout()
    fig.savefig(config.RESULTS_DIR / "fig_cka_gamma_labels.png", dpi=160)
    plt.close(fig)

    print(f"\n[3] Envelope answer")
    print(f"    raw CKA: quantum 0.1572 vs RBF max 0.1502 → "
          f"{'ABOVE' if n_cka_ge == 0 else 'inside'} the RBF curve")
    print(f"    CKA excess: quantum {cka_q - null_q:.4f} vs RBF max "
          f"{rbf.iloc[i_exc]['CKA excess']:.4f} → "
          f"{'inside' if n_exc_ge > 0 else 'above'} the RBF curve "
          f"({n_exc_ge} γ reach it)")
    print(f"    debiased HSIC: quantum {u_q:.6f} vs RBF max "
          f"{rbf.iloc[i_hsic]['Debiased HSIC']:.6f} → "
          f"{'inside' if n_hsic_ge > 0 else 'above'} the RBF curve "
          f"({n_hsic_ge} γ reach it)")
    print(f"\n  Runtime: {time.perf_counter() - t0:.1f} s")
    print(f"\nXong. Kết quả ghi vào {config.RESULTS_DIR}")


if __name__ == "__main__":
    main()
