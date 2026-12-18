"""Bandwidth-matched block RBF control for BTQK.

Review point 3: BTQK (6 blocks 10 qubits, average of six fidelity kernels) is
compared in the report with a "block RBF" whose bandwidth is fixed to
gamma = 1/(10·var(block)) per block, i.e. a bandwidth nobody chose to match the
quantum block kernel.  The existing numbers are BTQK 79.24, block RBF 80.62 and
single RBF 79.45 (nested_repeats_60d_results.csv), all tuned on C ∈ {1, 2}.
The comparison therefore confounds block structure with bandwidth.

This module builds the closest defensible classical twin:
    K_block(γ) = (1/6) Σ_b exp(-γ ||x_b - z_b||²),   same 6 blocks of 10-D
with ONE global γ, chosen per outer fold by maximising CKA between K_block(γ)
and the BTQK Gram of the same outer-train.  The match uses Gram matrices only,
never labels, and never the outer-validation samples.  The γ search is a
pre-registered two-stage grid: a coarse geometric grid from 0.005 to 2.0
(80 points) followed by a ±20 % refinement around the coarse maximum
(21 points).  C is then tuned exactly as in BTQK: inner 5-fold (seed 7),
C ∈ {1, 2}, outer folds scored once; outer seeds 42..51.

Why the match cannot be exact: each BTQK block kernel is a 10-qubit fidelity
kernel, not an RBF.  The CKA achieved by the best block-RBF bandwidth is
reported per fold, next to the CKA of the local gamma='scale' block RBF, so the
reader can see how much of the BTQK geometry the classical twin reproduces.
The comparison is still the defensible one: same block partition, same number
of classical kernels, same C grid, bandwidth matched on kernel geometry.

Chạy:  python -m sonar_qsvm.btqk_matched_block
Xuất:  results/btqk_matched_block.csv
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
from .quantum_kernel import block_kernel

SEEDS = list(range(config.RANDOM_STATE, config.RANDOM_STATE + 10))
C_GRID = [1.0, 2.0]                 # exactly the BTQK nested grid
COARSE_GAMMA = np.geomspace(0.005, 2.0, 80)
REFINE_FACTOR = 1.2                 # ±20 % around the coarse maximum
N_REFINE = 21


def _prep60(Xtr, Xva):
    """StandardScaler -> MinMax([0, pi]) fit on the outer-train only."""
    s = StandardScaler().fit(Xtr)
    m = MinMaxScaler((0, np.pi)).fit(s.transform(Xtr))
    return m.transform(s.transform(Xtr)), m.transform(s.transform(Xva))


def _block_rbf(A, B, gamma):
    """Average of six 10-D RBF kernels with one global bandwidth gamma."""
    ks = []
    for b in range(config.N_BLOCKS):
        sl = slice(b * config.QUBITS_PER_BLOCK,
                   (b + 1) * config.QUBITS_PER_BLOCK)
        ks.append(rbf_kernel(A[:, sl], B[:, sl], gamma=gamma))
    return np.mean(ks, axis=0)


def _block_rbf_local_scale(A, B):
    """The existing control: gamma = 1/(10·var(block)), different per block."""
    ks = []
    for b in range(config.N_BLOCKS):
        sl = slice(b * config.QUBITS_PER_BLOCK,
                   (b + 1) * config.QUBITS_PER_BLOCK)
        g = 1.0 / (config.QUBITS_PER_BLOCK * A[:, sl].var())
        ks.append(rbf_kernel(A[:, sl], B[:, sl], gamma=g))
    return np.mean(ks, axis=0)


def _match_gamma(A, K_bt):
    """Pre-registered coarse+refine γ search maximising CKA(K_block(γ), K_bt)."""
    coarse = [(float(g), cka(_block_rbf(A, A, g), K_bt)) for g in COARSE_GAMMA]
    g0 = max(coarse, key=lambda t: t[1])[0]
    fine = np.geomspace(g0 / REFINE_FACTOR, g0 * REFINE_FACTOR, N_REFINE)
    candidates = coarse + [(float(g), cka(_block_rbf(A, A, g), K_bt))
                           for g in fine]
    best_g, best_c = max(candidates, key=lambda t: t[1])
    return float(best_g), float(best_c)


def _nested_partition(X_raw, y, seed):
    """One outer partition; returns fold accuracies, picks and per-fold match."""
    outer = StratifiedKFold(config.N_SPLITS, shuffle=True, random_state=seed)
    inner = StratifiedKFold(config.INNER_SPLITS, shuffle=True,
                            random_state=config.INNER_SEED)
    scores, picks, fold_info = [], [], []
    for tr, va in outer.split(X_raw, y):
        A, B = _prep60(X_raw[tr], X_raw[va])
        yt = y[tr]

        K_bt = block_kernel(A, A[:1])[0]      # outer-train BTQK Gram
        assert abs(np.mean(np.diag(K_bt)) - 1.0) < 1e-9, "BTQK diag must be 1"
        g_star, cka_star = _match_gamma(A, K_bt)
        cka_local = cka(_block_rbf_local_scale(A, A), K_bt)

        K = _block_rbf(A, A, g_star)
        best_score, best_c = -1.0, C_GRID[0]
        for c in C_GRID:
            m = float(np.mean([
                accuracy_score(yt[iv], SVC(kernel="precomputed", C=c).fit(
                    K[np.ix_(it, it)], yt[it]).predict(K[np.ix_(iv, it)]))
                for it, iv in inner.split(K, yt)]))
            if m > best_score:
                best_score, best_c = m, c

        K_va = _block_rbf(B, A, g_star)
        acc = accuracy_score(
            y[va], SVC(kernel="precomputed", C=best_c).fit(
                K, yt).predict(K_va)) * 100
        scores.append(acc)
        picks.append(best_c)
        fold_info.append({"gamma_star": g_star, "cka_star": cka_star,
                          "cka_local_scale": cka_local})
    return scores, picks, fold_info


def main():
    t0 = time.perf_counter()
    print(config.SEP)
    print("  BTQK MATCHED BLOCK RBF — bandwidth matched by CKA, 10 partitions")
    print(config.SEP)
    X, y = data.load_raw()
    split = data.make_split(X, y)
    Xr, yr = split.X_train_raw, split.y_train
    print(f"  145 train samples; BTQK 6×10 qubit; C∈{C_GRID}; "
          f"γ grid {COARSE_GAMMA[0]}..{COARSE_GAMMA[-1]} + refine ±20%")

    per_seed, all_folds, all_picks, all_info = [], [], [], []
    for seed in SEEDS:
        folds, picks, info = _nested_partition(Xr, yr, seed)
        m = float(np.mean(folds))
        per_seed.append(m)
        all_folds.extend(folds)
        all_picks.append(picks)
        all_info.extend(info)
        print(f"  seed={seed}  {m:6.2f}  folds={[round(v, 2) for v in folds]} "
              f"  γ*={[round(i['gamma_star'], 4) for i in info]}  "
              f"CKA*={[round(i['cka_star'], 4) for i in info]}", flush=True)

    gammas = np.array([i["gamma_star"] for i in all_info])
    ckas = np.array([i["cka_star"] for i in all_info])
    ckas_local = np.array([i["cka_local_scale"] for i in all_info])

    row = {
        "Model": "Block RBF (6×10-D, global γ CKA-matched to BTQK), C∈{1,2}",
        "Protocol": "outer 5-fold (42..51), inner 5-fold (seed 7), "
                    "preprocessing fit on outer-train; γ matched per outer fold "
                    "on outer-train Gram, no labels",
        "Mean across seeds (%)": round(float(np.mean(per_seed)), 2),
        "SD across seeds (%)": round(float(np.std(per_seed)), 2),
        "Min (%)": round(float(np.min(per_seed)), 2),
        "Max (%)": round(float(np.max(per_seed)), 2),
        "N partitions": len(SEEDS),
        "Per-seed means": str([round(v, 2) for v in per_seed]),
        "Mean matched gamma": round(float(gammas.mean()), 4),
        "Matched gamma min": round(float(gammas.min()), 4),
        "Matched gamma max": round(float(gammas.max()), 4),
        "Mean CKA(block RBF, BTQK) at matched gamma": round(
            float(ckas.mean()), 4),
        "Mean CKA(block RBF, BTQK) at local gamma=scale": round(
            float(ckas_local.mean()), 4),
        "C picks (per seed)": str(all_picks),
        "Source": "computed here",
    }
    rows = [row]

    # Reference rows: read, never hard-code.  They are the existing protocol.
    ref_path = config.RESULTS_READ_DIR / "nested_repeats_60d_results.csv"
    if ref_path.exists():
        ref = pd.read_csv(ref_path)
        for name, label in [
            ("BTQK (6×10 qubit)", "BTQK (6×10 qubit), C∈{1,2} — reference"),
            ("Block RBF (average, 6×10-D)",
             "Block RBF (average, 6×10-D, local gamma=scale), C∈{1,2} — reference"),
            ("Single RBF 60-D (gamma=scale)",
             "Single RBF 60-D (gamma=scale), C∈{1,2} — reference"),
        ]:
            hit = ref[ref["Model"] == name]
            if len(hit):
                h = hit.iloc[0]
                rows.append({
                    "Model": label,
                    "Protocol": "existing nested_repeats_60d protocol; "
                                "numbers read from results CSV",
                    "Mean across seeds (%)": float(h["Mean across seeds (%)"]),
                    "SD across seeds (%)": float(h["SD across seeds (%)"]),
                    "Min (%)": float(h["Min (%)"]),
                    "Max (%)": float(h["Max (%)"]),
                    "N partitions": len(SEEDS),
                    "Per-seed means": h["Per-seed means"],
                    "Mean matched gamma": np.nan,
                    "Matched gamma min": np.nan,
                    "Matched gamma max": np.nan,
                    "Mean CKA(block RBF, BTQK) at matched gamma": np.nan,
                    "Mean CKA(block RBF, BTQK) at local gamma=scale": np.nan,
                    "C picks (per seed)": "",
                    "Source": ref_path.name,
                })

    out = pd.DataFrame(rows)
    btqk_mean = float([r for r in rows if r["Model"].startswith("BTQK")][0]
                      ["Mean across seeds (%)"]) if len(rows) > 1 else np.nan
    out["Delta vs BTQK reference (pp)"] = (
        out["Mean across seeds (%)"] - btqk_mean).round(2)
    out.to_csv(config.RESULTS_DIR / "btqk_matched_block.csv", index=False)

    print("\n" + config.SEP)
    print("  KẾT QUẢ")
    print(config.SEP)
    print(f"  matched block RBF: {row['Mean across seeds (%)']:.2f} "
          f"± {row['SD across seeds (%)']:.2f}  "
          f"(BTQK reference {btqk_mean:.2f}, Δ "
          f"{row['Mean across seeds (%)'] - btqk_mean:+.2f} pp)")
    print(f"  γ* across folds: {row['Matched gamma min']:.4f}.."
          f"{row['Matched gamma max']:.4f} (mean {row['Mean matched gamma']:.4f})")
    print(f"  CKA(block RBF, BTQK): matched {ckas.mean():.4f} vs "
          f"local gamma=scale {ckas_local.mean():.4f}")
    print(f"\n  Runtime: {time.perf_counter() - t0:.1f} s")
    print(f"Xong. Kết quả ghi vào {config.RESULTS_DIR}")


if __name__ == "__main__":
    main()
