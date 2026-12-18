"""Kiểm chứng độc lập hình học của RBF cùng bandwidth và quantum kernel.

Báo cáo có một hàng tạm thời cho RBF γ = 1.30 trong
``results/matched_rbf_geometry.csv`` (CKA 0.1321, null dạng đóng 0.0446,
r_λ 21.29, null mean 46.05). Module này tính lại từ đầu bằng implementation
riêng — không import các hàm chẩn đoán của package — trên đúng Protocol A:
145 mẫu train, 6-PC, Gram chuẩn hoá về đường chéo đơn vị.

Ba đại lượng được kiểm chứng:
    CKA(K, yyᵀ)                    — alignment với nhãn
    null dạng đóng                 — tr(HKH) / ((N−1)||HKH||_F), không chứa nhãn
    r_λ = sqrt(yᵀ(K + λI)⁻¹y)      — proxy RKHS, λ = 1e-3

Null của r_λ là mean qua 2000 hoán vị nhãn. Vì mean này là một biến ngẫu nhiên
Monte Carlo, module còn lặp 2000 hoán vị với 5 seed khác nhau để cho thấy
khoảng dao động; nhờ vậy có thể phân biệt "khác do seed" với "khác do công
thức". Không ghi đè file tạm thời của báo cáo.

Chạy:  python -m sonar_qsvm.matched_geometry_verify
Xuất:  results/matched_geometry_verify.csv
"""

import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import rbf_kernel

from . import config, data
from .preprocessing import Preprocessor
from .quantum_kernel import feature_map, gram, states

LAMBDA = 1e-3
N_PERM = 2000
NULL_SEEDS = list(range(config.RANDOM_STATE, config.RANDOM_STATE + 5))


# ---------------------------------------------------------------- công cụ riêng
def _unit_diag(K: np.ndarray) -> np.ndarray:
    d = np.diag(K)
    v = 1.0 / np.sqrt(np.maximum(d, 1e-12))
    return np.outer(v, v) * K


def _centre(K: np.ndarray) -> np.ndarray:
    n = len(K)
    H = np.eye(n) - np.ones((n, n)) / n
    return H @ K @ H


def _cka(K1: np.ndarray, K2: np.ndarray) -> float:
    """CKA đầy đủ, dùng cho giá trị quan sát và một kiểm tra công thức tắt."""
    A, B = _centre(K1), _centre(K2)
    denom = float(np.linalg.norm(A, "fro") * np.linalg.norm(B, "fro"))
    return float(np.sum(A * B) / denom) if denom > 1e-15 else 0.0


def _cka_null_closed_form(K: np.ndarray) -> float:
    """E[CKA] dưới hoán vị nhãn: tr(HKH) / ((N−1)||HKH||_F)."""
    n = len(K)
    A = _centre(K)
    return float(np.trace(A) / ((n - 1) * np.linalg.norm(A, "fro")))


def _rkhs(K: np.ndarray, y: np.ndarray, lam: float = LAMBDA) -> float:
    n = len(K)
    return float(np.sqrt(max(0.0, y @ np.linalg.solve(
        K + lam * np.eye(n), y))))


def _permutation_nulls(K: np.ndarray, y: np.ndarray, n_perm: int, seed: int):
    """r_λ và CKA dưới cùng một chuỗi hoán vị nhãn.

    CKA dùng dạng tắt: với c = Hy, H yyᵀ H = ccᵀ, nên
        CKA = cᵀ A c / (||A||_F · cᵀc),  A = HKH.
    Một assert trong lần gọi đầu so dạng tắt với ``_cka`` đầy đủ.
    """
    n = len(K)
    H = np.eye(n) - np.ones((n, n)) / n
    A = H @ K @ H
    norm_a = float(np.linalg.norm(A, "fro"))

    rng = np.random.default_rng(seed)
    sh = y.copy()
    r_vals, c_vals = [], []
    checked = False
    for _ in range(n_perm):
        rng.shuffle(sh)
        r_vals.append(_rkhs(K, sh))
        c = H @ sh
        cka_fast = float((c @ A @ c) / (norm_a * float(c @ c)))
        if not checked:
            cka_full = _cka(K, np.outer(sh, sh))
            assert abs(cka_fast - cka_full) < 1e-12, (
                f"công thức tắt CKA sai: {cka_fast} vs {cka_full}")
            checked = True
        c_vals.append(cka_fast)
    return np.array(r_vals), np.array(c_vals)


def main():
    print(config.SEP)
    print("  KIỂM CHỨNG HÌNH HỌC KHỚP BANDWIDTH — 145 mẫu train, 6-PC")
    print(config.SEP)

    X, y = data.load_raw()
    split = data.make_split(X, y)
    prep = Preprocessor().fit(split.X_train_raw)
    A = prep.transform(split.X_train_raw)          # 6-PC angle-scaled
    yt = split.y_train
    n = len(yt)
    Y = np.outer(yt, yt)
    print(f"    n = {n} ({int((yt == 1).sum())} mine / {int((yt == -1).sum())} rock); "
          f"λ = {LAMBDA:g}; {N_PERM} hoán vị nhãn")

    # Gram lượng tử: |<φ(x)|φ(z)>|²; đường chéo đã bằng 1 nhưng vẫn chuẩn hoá
    # để mọi kernel đi qua đúng một phép biến đổi.
    K_quantum = _unit_diag(gram(states(A, feature_map)))
    kernels = [
        ("Gaussian RBF (gamma=1.30)", 1.30,
         _unit_diag(rbf_kernel(A, gamma=1.30))),
        ("Gaussian RBF (gamma=2.00)", 2.00,
         _unit_diag(rbf_kernel(A, gamma=2.00))),
        ("Quantum adjacent ZZ (gamma n/a)", np.nan, K_quantum),
    ]

    # Hàng tạm thời của báo cáo: chỉ có RBF γ = 1.30.
    repo = None
    repo_path = config.RESULTS_READ_DIR / "matched_rbf_geometry.csv"
    if repo_path.exists():
        repo = pd.read_csv(repo_path).iloc[0]
        print(f"    Đọc hàng tạm thời: {repo_path}")

    # Cross-check hàng quantum với kernel_null_table.csv (cùng công thức).
    null_tab = None
    null_path = config.RESULTS_READ_DIR / "kernel_null_table.csv"
    if null_path.exists():
        tab = pd.read_csv(null_path)
        hit = tab[tab["Kernel"] == "Quantum Kernel"]
        if len(hit):
            null_tab = hit.iloc[0]

    rows = []
    for name, gam, K in kernels:
        rank = int(np.linalg.matrix_rank(K))
        cka_obs = _cka(K, Y)
        cka_null = _cka_null_closed_form(K)
        r_obs = _rkhs(K, yt)

        # Null r_λ: seed chính + bốn seed khác để đo độ bất định Monte Carlo.
        r_primary, c_primary = _permutation_nulls(K, yt, N_PERM, NULL_SEEDS[0])
        seed_means = [float(np.mean(r_primary))]
        for s in NULL_SEEDS[1:]:
            r_s, _ = _permutation_nulls(K, yt, N_PERM, s)
            seed_means.append(float(np.mean(r_s)))
        r_null_mean = float(np.mean(r_primary))
        r_null_sd = float(np.std(r_primary))
        r_mc_se = r_null_sd / np.sqrt(N_PERM)

        row = {
            "Kernel": name,
            "gamma": gam,
            "Rank": rank,
            "CKA observed": round(cka_obs, 4),
            "CKA null (closed form)": round(cka_null, 4),
            "CKA excess": round(cka_obs - cka_null, 4),
            "CKA null permutation mean": round(float(np.mean(c_primary)), 4),
            "CKA null permutation SD": round(float(np.std(c_primary)), 4),
            "r_lambda (lambda=1e-3)": round(r_obs, 2),
            "r_lambda null mean": round(r_null_mean, 2),
            "r_lambda null SD": round(r_null_sd, 2),
            "r_lambda null MC SE": round(float(r_mc_se), 3),
            "r_lambda / null": round(r_obs / r_null_mean, 3),
            "r_lambda null mean across 5 seeds (min-max)":
                f"[{min(seed_means):.2f}, {max(seed_means):.2f}]",
            "Null permutations": N_PERM,
            "Repo CKA observed": np.nan,
            "Repo CKA null (closed form)": np.nan,
            "Repo CKA excess": np.nan,
            "Repo r_lambda": np.nan,
            "Repo r_lambda null mean": np.nan,
            "Repo r_lambda / null": np.nan,
            "Delta CKA observed": np.nan,
            "Delta r_lambda": np.nan,
            "Delta r_lambda null mean": np.nan,
            "Repo source": "",
        }

        if repo is not None and gam == 1.30:
            row.update({
                "Repo CKA observed": float(repo["CKA observed"]),
                "Repo CKA null (closed form)": float(repo["CKA null (closed form)"]),
                "Repo CKA excess": float(repo["CKA excess"]),
                "Repo r_lambda": float(repo["r_lambda"]),
                "Repo r_lambda null mean": float(repo["r_lambda null mean"]),
                "Repo r_lambda / null": float(repo["r_lambda / null"]),
                "Delta CKA observed": round(
                    cka_obs - float(repo["CKA observed"]), 4),
                "Delta r_lambda": round(
                    r_obs - float(repo["r_lambda"]), 2),
                "Delta r_lambda null mean": round(
                    r_null_mean - float(repo["r_lambda null mean"]), 2),
                "Repo source": "results/matched_rbf_geometry.csv (provisional)",
            })
        rows.append(row)

    out = pd.DataFrame(rows)
    out.to_csv(config.RESULTS_DIR / "matched_geometry_verify.csv", index=False)

    print("\n[1] Hình học:")
    for r in rows:
        print(f"    {r['Kernel']:34s} rank {r['Rank']:3d}  "
              f"CKA {r['CKA observed']:.4f} (null {r['CKA null (closed form)']:.4f}, "
              f"excess {r['CKA excess']:+.4f})  "
              f"r_λ {r['r_lambda (lambda=1e-3)']:7.2f}  null {r['r_lambda null mean']:6.2f}  "
              f"ratio {r['r_lambda / null']:.3f}")

    print("\n[2] So với hàng tạm thời RBF γ=1.30:")
    m = [r for r in rows if r["Kernel"].endswith("(gamma=1.30)")][0]
    print(f"    CKA        repo {m['Repo CKA observed']:.4f}  "
          f"recomputed {m['CKA observed']:.4f}  Δ {m['Delta CKA observed']:+.4f}")
    print(f"    CKA null   repo {m['Repo CKA null (closed form)']:.4f}  "
          f"recomputed {m['CKA null (closed form)']:.4f}")
    print(f"    r_λ        repo {m['Repo r_lambda']:.2f}  "
          f"recomputed {m['r_lambda (lambda=1e-3)']:.2f}  Δ {m['Delta r_lambda']:+.2f}")
    print(f"    null mean  repo {m['Repo r_lambda null mean']:.2f}  "
          f"recomputed {m['r_lambda null mean']:.2f}  Δ {m['Delta r_lambda null mean']:+.2f}  "
          f"(MC SE {m['r_lambda null MC SE']:.3f}; 5 seed "
          f"{m['r_lambda null mean across 5 seeds (min-max)']})")
    print(f"    ratio      repo {m['Repo r_lambda / null']:.3f}  "
          f"recomputed {m['r_lambda / null']:.3f}")

    if null_tab is not None:
        q = [r for r in rows if r["Kernel"].startswith("Quantum")][0]
        print("\n[3] Cross-check quantum với kernel_null_table.csv:")
        print(f"    CKA        repo {float(null_tab['CKA observed']):.4f}  "
              f"recomputed {q['CKA observed']:.4f}")
        print(f"    r_λ        repo {float(null_tab['r_lambda']):.2f}  "
              f"recomputed {q['r_lambda (lambda=1e-3)']:.2f}")
        print(f"    null mean  repo {float(null_tab['r_lambda null mean']):.2f}  "
              f"recomputed {q['r_lambda null mean']:.2f}  "
              f"(5 seed {q['r_lambda null mean across 5 seeds (min-max)']})")

    print(f"\nXong. Kết quả ghi vào {config.RESULTS_DIR}")


if __name__ == "__main__":
    main()
