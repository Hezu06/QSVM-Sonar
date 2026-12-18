"""Chẩn đoán hình học hạt nhân: CKA, null hoán vị, proxy RKHS.

Sinh ra các file mà báo cáo đọc trong mục 5.5:
    results/kernel_alignment_rkhs_results.csv
    results/kernel_permutation_results.csv
    results/kernel_sensitivity_results.csv

Ba điểm phương pháp cần lưu ý (chúng là nội dung khoa học của module này):

1. Null hoán vị của CKA có dạng đóng tr(HKH)/((N-1)||HKH||_F) — KHÔNG chứa nhãn.
   Vì vậy "excess" sau khi trừ null vẫn mang thành phần phổ, và không thể dùng như
   thước đo alignment thuần khiết để so sánh chéo kernel.

2. r_lambda bị chi phối bởi rank deficiency (kernel hạng thấp) và condition number.
   Kernel identity — hoàn toàn vô dụng — lại có r_lambda thấp nhất, chứng minh rằng
   "r_lambda thấp" không đồng nghĩa với "biểu diễn tốt".

3. Vì vậy module đưa vào hai kernel tham chiếu (identity, random Wishart) để người
   đọc thấy ngay thang đo thực sự nằm ở đâu.

Chạy:  python -m sonar_qsvm.diagnostics
"""

import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import linear_kernel, polynomial_kernel, rbf_kernel

from . import config, data
from .preprocessing import Preprocessor, gamma_scale_of
from .quantum_kernel import gram, kernel_diagnostics, states

# ---------------------------------------------------------------- công cụ

def unit_diag_normalize(K: np.ndarray) -> np.ndarray:
    """Chuẩn hoá về đường chéo đơn vị để Tr(K)=N — điều kiện của Huang et al."""
    d = np.diag(K)
    v = 1.0 / np.sqrt(np.maximum(d, 1e-12))
    return np.outer(v, v) * K


def cka(K1: np.ndarray, K2: np.ndarray) -> float:
    """Centered Kernel Alignment (Kornblith et al. 2019)."""
    n = len(K1)
    H = np.eye(n) - np.ones((n, n)) / n
    A, B = H @ K1 @ H, H @ K2 @ H
    denom = np.sqrt(np.sum(A * A) * np.sum(B * B))
    return float(np.sum(A * B) / denom) if denom > 1e-12 else 0.0


def cka_null_closed_form(K: np.ndarray) -> tuple[float, float]:
    """Kỳ vọng và độ lệch chuẩn của CKA dưới hoán vị nhãn, dạng đóng.

    E[CKA] = tr(HKH) / ((N-1) ||HKH||_F).  Đại lượng này không chứa nhãn.
    Trả về (mean, theoretical_scale) với scale = tr/||·||_F dùng để đối chiếu.
    """
    n = len(K)
    H = np.eye(n) - np.ones((n, n)) / n
    A = H @ K @ H
    mean = float(np.trace(A) / ((n - 1) * np.linalg.norm(A, "fro")))
    return mean, float(np.trace(A) / np.linalg.norm(A, "fro"))


def rkhs_proxy(K: np.ndarray, y: np.ndarray, lam: float = 1e-3) -> float:
    """r_lambda = sqrt(y^T (K + lam I)^{-1} y)."""
    n = len(K)
    return float(np.sqrt(max(0.0, y @ np.linalg.solve(
        K + lam * np.eye(n), y))))


def _wishart_kernel(n: int, rank: int = 20, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    G = rng.standard_normal((n, rank))
    return G @ G.T


# ---------------------------------------------------------------- chạy

def main():
    print(config.SEP)
    print("  CHẨN ĐOÁN HÌNH HỌC HẠT NHÂN")
    print(config.SEP)

    X, y = data.load_raw()
    split = data.make_split(X, y)
    prep = Preprocessor().fit(split.X_train_raw)
    A = prep.transform(split.X_train_raw)
    S_A = states(A)
    n = len(A)
    gamma_scale = gamma_scale_of(A)      # sklearn: 1/(n_features * var)

    RAW = {
        "Linear": linear_kernel(A),
        "Polynomial (d=3)": polynomial_kernel(A, Y=A, degree=3, coef0=0.0),
        "Gaussian RBF": rbf_kernel(A, gamma=gamma_scale),
        "Quantum Kernel": gram(S_A),
    }
    RAW["Polynomial (d=3)"] = polynomial_kernel(
        A, Y=A, degree=3, gamma=gamma_scale, coef0=0.0)
    NORM = {k: unit_diag_normalize(v) for k, v in RAW.items()}
    REF = {
        "Identity (no information)": np.eye(n),
        "Random Wishart (n=20 features)": unit_diag_normalize(
            _wishart_kernel(n, 20)),
    }
    Y_mat = np.outer(split.y_train, split.y_train)

    # ------------------------------------------------ bảng alignment + RKHS
    rows = []
    for name, K in list(NORM.items()) + list(REF.items()):
        diag = kernel_diagnostics(K, split.y_train)
        rows.append({
            "Kernel": name,
            "CKA": round(cka(K, Y_mat), 4),
            "Regularized RKHS Proxy r_lambda (lambda=1e-3)": round(
                rkhs_proxy(K, split.y_train), 2),
            "Gram Rank": diag["rank"],
            "Effective Rank (participation ratio)": diag["effective_rank"],
            "Nullspace Floor sqrt(N(1-rank/N)/lambda)": round(
                float(np.sqrt(n * (1 - diag["rank"] / n) / 1e-3))
                if diag["rank"] < n else 0.0, 2),
        })
    pd.DataFrame(rows).to_csv(
        config.RESULTS_DIR / "kernel_alignment_rkhs_results.csv", index=False)
    print("\n[1] Alignment + RKHS:")
    for r in rows:
        print(f"    {r['Kernel']:32s} CKA {r['CKA']:.4f}  "
              f"r_lambda {r['Regularized RKHS Proxy r_lambda (lambda=1e-3)']:8.2f}  "
              f"rank {r['Gram Rank']}")

    # ------------------------------------------------ null hoán vị (5000)
    print(f"\n[2] Null hoán vị ({config.N_PERMUTATIONS} lần) — chỉ cho hai kernel "
          f"đầy đủ hạng, vì null dạng đóng đã chứng minh đủ:")
    rng = np.random.default_rng(1)
    perm_rows = []
    shuffled = split.y_train.copy()
    null_cka = {"Gaussian RBF": [], "Quantum Kernel": []}
    null_r = {"Gaussian RBF": [], "Quantum Kernel": []}
    diff_cka = []
    for _ in range(config.N_PERMUTATIONS):
        rng.shuffle(shuffled)
        Yp = np.outer(shuffled, shuffled)
        c_q = cka(NORM["Quantum Kernel"], Yp)
        c_r = cka(NORM["Gaussian RBF"], Yp)
        null_cka["Quantum Kernel"].append(c_q)
        null_cka["Gaussian RBF"].append(c_r)
        diff_cka.append(c_q - c_r)
        null_r["Quantum Kernel"].append(rkhs_proxy(NORM["Quantum Kernel"], shuffled))
        null_r["Gaussian RBF"].append(rkhs_proxy(NORM["Gaussian RBF"], shuffled))

    for name in ["Gaussian RBF", "Quantum Kernel"]:
        obs_c = cka(NORM[name], Y_mat)
        obs_r = rkhs_proxy(NORM[name], split.y_train)
        nc = np.array(null_cka[name])
        nr = np.array(null_r[name])
        perm_rows.append({
            "Kernel": name,
            "CKA Observed": round(obs_c, 4),
            "CKA Permutation Null (mean)": round(float(nc.mean()), 4),
            "CKA Permutation Null (sd)": round(float(nc.std()), 4),
            "CKA Excess over Null": round(obs_c - float(nc.mean()), 4),
            "CKA p-value": round(float((np.sum(nc >= obs_c) + 1) /
                                       (config.N_PERMUTATIONS + 1)), 4),
            "r_lambda Observed": round(obs_r, 2),
            "r_lambda Null (mean)": round(float(nr.mean()), 2),
            "r_lambda Ratio to Null": round(obs_r / float(nr.mean()), 3),
            "r_lambda p-value": round(float((np.sum(nr <= obs_r) + 1) /
                                            (config.N_PERMUTATIONS + 1)), 4),
            "CKA 95% Null Interval": "",
        })
        print(f"    {name:18s} CKA obs {obs_c:.4f}  null {nc.mean():.4f}  "
              f"excess {obs_c - nc.mean():.4f}")

    diff = np.array(diff_cka)
    obs_diff = (cka(NORM["Quantum Kernel"], Y_mat)
                - cka(NORM["Gaussian RBF"], Y_mat))
    perm_rows.append({
        "Kernel": "Quantum minus RBF (paired)",
        "CKA Observed": round(float(obs_diff), 4),
        "CKA Permutation Null (mean)": round(float(diff.mean()), 4),
        "CKA Permutation Null (sd)": round(float(diff.std()), 4),
        "CKA Excess over Null": round(float(obs_diff - diff.mean()), 4),
        "CKA p-value": round(float((np.sum(np.abs(diff) >= abs(obs_diff)) + 1) /
                                   (config.N_PERMUTATIONS + 1)), 4),
        "r_lambda Observed": None, "r_lambda Null (mean)": None,
        "r_lambda Ratio to Null": None, "r_lambda p-value": None,
        "CKA 95% Null Interval": f"[{np.percentile(diff, 2.5):.4f}, "
                                 f"{np.percentile(diff, 97.5):.4f}]",
    })
    print(f"    paired diff {obs_diff:+.4f}  null {diff.mean():+.4f}  "
          f"p={perm_rows[-1]['CKA p-value']:.3f}")
    pd.DataFrame(perm_rows).to_csv(
        config.RESULTS_DIR / "kernel_permutation_results.csv", index=False)

    # ------------------------------------------------ độ nhạy lambda
    sens = []
    for lam in config.LAMBDA_GRID:
        sens.append({
            "lambda": f"{lam:.0e}",
            **{k: round(rkhs_proxy(v, split.y_train, lam), 2)
               for k, v in NORM.items()},
        })
    pd.DataFrame(sens).to_csv(
        config.RESULTS_DIR / "kernel_sensitivity_results.csv", index=False)
    print("\n[3] Độ nhạy lambda:")
    for s in sens:
        print("    " + "  ".join(f"{k}={v}" for k, v in s.items()))

    # ------------------------------------------------ null cho MỌI kernel
    # Dạng đóng E[CKA] = tr(HKH)/((N-1)||HKH||_F) không chứa nhãn, nên dùng
    # được cho cả bốn kernel và hai kernel tham chiếu mà không cần hoán vị.
    # Trước đây Table XI của paper trích null của Linear/Poly/Wishart từ một log
    # thăm dò không kèm script; bảng này thay thế chúng bằng giá trị tất định.
    null_rows = []
    for name, K in list(NORM.items()) + list(REF.items()):
        obs = cka(K, Y_mat)
        mu, _ = cka_null_closed_form(K)
        r = rkhs_proxy(K, split.y_train)
        null_rows.append({
            "Kernel": name,
            "Rank": kernel_diagnostics(K)["rank"],
            "CKA observed": round(obs, 4),
            "CKA null (closed form)": round(mu, 4),
            "CKA excess": round(obs - mu, 4),
            "r_lambda": round(r, 2),
        })

    # Null hoán vị cho r_lambda của MỌI kernel: mẫu số cho cột "r_lambda / Null"
    # của Table XI. Trước đây cột đó chỉ có giá trị cho RBF và Quantum.
    n_perm_r = 2000
    rng_r = np.random.default_rng(3)
    sh_r = split.y_train.copy()
    r_nulls = {name: [] for name in list(NORM) + list(REF)}
    for _ in range(n_perm_r):
        rng_r.shuffle(sh_r)
        for name, K in list(NORM.items()) + list(REF.items()):
            r_nulls[name].append(rkhs_proxy(K, sh_r))
    for row in null_rows:
        mu_r = float(np.mean(r_nulls[row["Kernel"]]))
        row["r_lambda null mean"] = round(mu_r, 2)
        row["r_lambda / null"] = round(row["r_lambda"] / mu_r, 3)
        row["r_lambda null permutations"] = n_perm_r
    pd.DataFrame(null_rows).to_csv(
        config.RESULTS_DIR / "kernel_null_table.csv", index=False)
    print("\n[4] Null dạng đóng cho mọi kernel:")
    for r in null_rows:
        print(f"    {r['Kernel']:32s} CKA {r['CKA observed']:.4f}  "
              f"null {r['CKA null (closed form)']:.4f}  excess {r['CKA excess']:+.4f}")

    # ------------------------------------------------ excess theo gamma
    # Paper trích excess của RBF tại γ = 0.39 / 1.0 / 2.0 và độ lớn của nó tính
    # theo độ lệch chuẩn của null hoán vị. Trước đây các con số đó không có
    # artifact. Ở đây mỗi γ có null hoán vị riêng (2000 lần) để lấy được SD.
    n_perm_g = 2000
    g_rows = []
    print(f"\n[5] Excess của RBF theo γ (null hoán vị {n_perm_g} lần mỗi γ):")
    for gam in [gamma_scale, 1.301, 1.0, 2.0]:
        K = unit_diag_normalize(rbf_kernel(A, gamma=gam))
        obs = cka(K, Y_mat)
        obs_q = cka(NORM["Quantum Kernel"], Y_mat)
        rng_g = np.random.default_rng(2)
        sh = split.y_train.copy()
        nulls, gaps = [], []
        for _ in range(n_perm_g):
            rng_g.shuffle(sh)
            Yp = np.outer(sh, sh)
            nulls.append(cka(K, Yp))
            # Hiệu quantum − RBF trên CÙNG nhãn hoán vị. SD của nó là mẫu số cho
            # phát biểu "quantum lead at the tuned bandwidth là x SD" — trước
            # đây con số đó được trích mà không có artifact.
            gaps.append(obs_q - cka(K, Yp))
        nulls = np.array(nulls)
        gaps = np.array(gaps)
        exc = obs - nulls.mean()
        obs_gap = obs_q - obs
        g_rows.append({
            "gamma": round(float(gam), 3),
            "CKA observed": round(obs, 4),
            "Null mean": round(float(nulls.mean()), 4),
            "Null SD": round(float(nulls.std()), 4),
            "Excess": round(float(exc), 4),
            "Excess / Null SD": round(float(exc / nulls.std()), 1),
            "Quantum minus RBF (observed)": round(float(obs_gap), 4),
            "Quantum minus RBF null SD": round(float(gaps.std()), 4),
            "Quantum minus RBF / SD": round(float(obs_gap / gaps.std()), 1),
            "Permutations": n_perm_g,
        })
        print(f"    γ={gam:5.3f}  CKA {obs:.4f}  null {nulls.mean():.4f} "
              f"± {nulls.std():.4f}  excess {exc:+.4f} = {exc/nulls.std():.1f} SD")
    pd.DataFrame(g_rows).to_csv(
        config.RESULTS_DIR / "kernel_excess_by_gamma.csv", index=False)

    # ------------------------------------------------ phân rã r_lambda
    # r_λ² = yᵀ(K+λI)^{-1}y bị chi phối bởi các trị riêng nhỏ hơn λ. Bảng này
    # nói rõ bao nhiêu phần trăm của r_λ² đến từ bao nhiêu hướng như vậy.
    dec_rows = []
    lam = 1e-3
    for name, K in list(NORM.items()) + list(REF.items()):
        w, V = np.linalg.eigh(K)
        proj = (V.T @ split.y_train) ** 2          # đóng góp từng hướng
        contrib = proj / (np.clip(w, 0, None) + lam)
        null = w <= 1e-12
        small = w < lam
        dec_rows.append({
            "Kernel": name,
            "Rank": int((~null).sum()),
            "Directions in null space": int(null.sum()),
            "Share of r_lambda^2 from null space (%)": round(
                float(100 * contrib[null].sum() / contrib.sum()), 1),
            "Directions with lambda < lam": int(small.sum()),
            "Share of r_lambda^2 from those directions (%)": round(
                float(100 * contrib[small].sum() / contrib.sum()), 1),
        })
    pd.DataFrame(dec_rows).to_csv(
        config.RESULTS_DIR / "rkhs_decomposition_results.csv", index=False)
    print(f"\n[6] Phân rã r_λ (λ={lam:g}):")
    for r in dec_rows:
        print(f"    {r['Kernel']:32s} rank {r['Rank']:3d}  "
              f"null {r['Directions in null space']:3d} hướng "
              f"({r['Share of r_lambda^2 from null space (%)']:5.1f}%)  "
              f"<lam {r['Directions with lambda < lam']:3d} hướng "
              f"({r['Share of r_lambda^2 from those directions (%)']:5.1f}%)")

    print(f"\nXong. Kết quả ghi vào {config.RESULTS_DIR}")


if __name__ == "__main__":
    main()
