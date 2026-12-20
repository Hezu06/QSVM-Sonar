"""Artifact cho hai phép đo trung tâm của paper: bandwidth-equivalence và g.

Vì sao cần module này. Kết luận của đồ án không dựa trên accuracy mà dựa trên
một phép đo kernel-level: 6-qubit fidelity kernel gần với một RBF đẳng hướng ở
γ ≈ 1.31 (CKA = 0.89), và biến thể chỉ angle-encoding gần như trùng RBF ở
γ ≈ 0.25 (CKA = 0.999). Con số đó cùng với geometric difference
g(Quantum‖RBF) ≈ 12.3 so với g(RBF‖Quantum) ≈ 2.4 đã được trích trong paper và
báo cáo, nhưng trước đây không có artifact nào sinh ra chúng — chúng chỉ tồn tại
trong log thăm dò. Module này sinh ra:

    results/bandwidth_match_results.csv
    results/geometric_difference_results.csv

Hai điểm phương pháp:

1. Việc fit γ chỉ dùng Gram matrix của tập train, KHÔNG dùng nhãn. Vì vậy phép
   so sánh "quantum ≈ RBF(γ*)" không thể là kết quả của việc dò nhãn.

2. g là đại lượng nhạy với regularization vì K2^{-1/2} phân kỳ trên các trị
   riêng nhỏ; do đó g được quét theo λ chứ không báo một điểm duy nhất. Tính
   bất đối xứng g(A‖B) ≠ g(B‖A) là nội dung, không phải lỗi.

Chạy:  python -m sonar_qsvm.bandwidth
"""

import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import rbf_kernel

from . import config, data, models
from .diagnostics import cka
from .preprocessing import Preprocessor, gamma_scale_of
from .quantum_kernel import (feature_map_ent_only, feature_map_ring2,
                             feature_map_ry_only, gram, kernel_diagnostics,
                             states)

# Upper edge raised to 20: với ring ZZ, CKA đạt cực đại quanh γ≈4, nên lưới
# cũ (tới 4.0) đặt cực đại đúng ở biên — không kiểm chứng được nó là cực đại thật.
GAMMA_GRID = np.geomspace(0.02, 20.0, 300)
LAMBDAS = [1e-4, 1e-3, 1e-2, 1e-1]


# ------------------------------------------------------ Huang geometric difference

def _unit_diag(K):
    v = 1.0 / np.sqrt(np.maximum(np.diag(K), 1e-12))
    return np.outer(v, v) * K


def _sqrtm_psd(M):
    w, V = np.linalg.eigh(M)
    return V @ np.diag(np.sqrt(np.clip(w, 0, None))) @ V.T


def geometric_difference(K1, K2, lam):
    """|| sqrt(K1) (K2 + lam I)^{-1/2} ||_*  (Huang et al. 2021, Eq. 5).

    Spectral (operator) norm = largest singular value; the matrix under the
    norm is not symmetric in general.  Huang et al. define
    g(K1 || K2) = sqrt(|| sqrt(K2) K1^{-1} sqrt(K2) ||_inf) with K2 + lam I in
    place of K2, so this function returns g_Huang(K2 || K1): the argument
    order is reversed relative to the paper.  Both K1 and K2 must have a unit
    diagonal (callers apply _unit_diag), hence Tr(K1) = Tr(K2) = N.
    """
    w, V = np.linalg.eigh(K2)
    inv = V @ np.diag(1.0 / np.sqrt(np.clip(w, 0, None) + lam)) @ V.T
    M = _sqrtm_psd(K1) @ inv
    return float(np.linalg.svd(M, compute_uv=False)[0])


# ------------------------------------------------------------------ pipeline

def main():
    print(config.SEP)
    print("  BANDWIDTH EQUIVALENCE + GEOMETRIC DIFFERENCE")
    print(config.SEP)

    X, y = data.load_raw()
    split = data.make_split(X, y)
    prep = Preprocessor().fit(split.X_train_raw)
    A = prep.transform(split.X_train_raw)
    gamma_scale = gamma_scale_of(A)

    maps = {
        "Full (RY + ZZ)": gram(states(A)),
        "RY only": gram(states(A, feature_map_ry_only)),
        "Entangling only": gram(states(A, feature_map_ent_only)),
        "Ring ZZ, 2 reps": gram(states(A, feature_map_ring2)),
    }

    # ------------------------------------------------ khớp bandwidth bằng CKA
    print(f"\n[1] Khớp RBF vào từng feature map theo CKA (γ_scale = {gamma_scale:.4f})")
    rows = []
    matched = {}
    for name, K in maps.items():
        g_best, c_best = models.bandwidth_matched_rbf(K, A, gamma_grid=GAMMA_GRID)
        matched[name] = g_best
        # Chất lượng khớp ngoài CKA: tương quan Pearson và RMSE trên các phần tử
        # ngoài đường chéo. Paper trích hai số này (0.87/0.077 cho map đầy đủ,
        # 0.999/0.028 cho RY-only) nhưng trước đây chỉ có trong log thăm dò.
        K_rbf = rbf_kernel(A, gamma=g_best)
        off = ~np.eye(len(A), dtype=bool)
        xq, xr = K[off], K_rbf[off]
        corr = float(np.corrcoef(xq, xr)[0, 1])
        rmse = float(np.sqrt(np.mean((xq - xr) ** 2)))
        c_scale = cka(K, rbf_kernel(A, gamma=gamma_scale))
        cond_q = kernel_diagnostics(K)["condition_number"]
        cond_r = kernel_diagnostics(rbf_kernel(A, gamma=g_best))["condition_number"]
        rows.append({
            "Feature map": name,
            "Best gamma": round(float(g_best), 3),
            "CKA at best gamma": round(float(c_best), 4),
            "Off-diagonal correlation at best": round(corr, 4),
            "RMSE at best": round(rmse, 4),
            "CKA at gamma_scale": round(float(c_scale), 4),
            "gamma_scale": round(float(gamma_scale), 4),
            "Condition number (map)": float(f"{cond_q:.3e}"),
            "Condition number (RBF at best)": float(f"{cond_r:.3e}"),
            "Conditioning ratio (map / RBF)": round(float(cond_q / cond_r), 1),
        })
        print(f"    {name:18s} γ*={g_best:6.3f}  CKA={c_best:.4f}  "
              f"corr={corr:.3f}  RMSE={rmse:.3f}  "
              f"(tại γ_scale: {c_scale:.4f})  cond {cond_q:.1e} vs {cond_r:.1e} "
              f"→ tỉ số {cond_q/cond_r:.1f}")
    pd.DataFrame(rows).to_csv(
        config.RESULTS_DIR / "bandwidth_match_results.csv", index=False)

    # ------------------------------------------------ geometric difference
    # g PHẢI được báo ở cả hai bandwidth, vì hai bandwidth cho hai câu chuyện
    # rất khác nhau và trước đây chỉ một trong hai được trích:
    #   - tại γ* (bandwidth mà quantum kernel thực sự có): g ≈ 2.5 / 3.6,
    #     tức hai kernel xấp xỉ lẫn nhau — đúng như kết luận bandwidth.
    #   - tại γ_scale của sklearn (0.39), một bandwidth quantum kernel KHÔNG
    #     có: g ≈ 12.3 / 2.4. Con số 12.3 hay được trích, nhưng nó so một
    #     kernel với một RBF ở bandwidth khác, nên không nói gì về feature map.
    g_full = matched["Full (RY + ZZ)"]
    K_q = _unit_diag(maps["Full (RY + ZZ)"])
    variants = [
        ("Quantum vs RBF at matched gamma", g_full),
        ("Quantum vs RBF at gamma_scale", gamma_scale),
        ("Quantum vs RBF at tuned gamma=2.0", 2.0),
    ]
    print(f"\n[2] Geometric difference, quét λ, tại ba bandwidth")
    g_rows = []
    for label, gam in variants:
        K_r = _unit_diag(rbf_kernel(A, gamma=gam))
        for lam in LAMBDAS:
            g_qr = geometric_difference(K_q, K_r, lam)
            g_rq = geometric_difference(K_r, K_q, lam)
            g_rows.append({
                "Comparison": label, "gamma": round(float(gam), 3),
                "lambda": f"{lam:.0e}",
                "g(Quantum || RBF)": round(g_qr, 1),
                "g(RBF || Quantum)": round(g_rq, 1),
            })
            print(f"    {label:36s} γ={gam:5.3f} λ={lam:<7.0e} "
                  f"g(Q‖R)={g_qr:7.2f}  g(R‖Q)={g_rq:6.2f}")
    # kiểm tra tỉnh: g(K‖K) phải bằng 1
    sanity = geometric_difference(K_r, K_r, 1e-3)
    g_rows.append({"Comparison": "g(RBF || RBF) — sanity", "gamma": "",
                   "lambda": "1e-03", "g(Quantum || RBF)": round(sanity, 4),
                   "g(RBF || Quantum)": round(sanity, 4)})
    print(f"    sanity g(RBF‖RBF) = {sanity:.4f} (phải là 1.0)")
    pd.DataFrame(g_rows).to_csv(
        config.RESULTS_DIR / "geometric_difference_results.csv", index=False)

    # ------------------------------------------------ g tại γ* cho TỪNG biến thể
    # Câu hỏi reviewer sẽ hỏi: nếu ring ZZ là biến thể tốt nhất, thì RBF có xấp
    # xỉ được nó không? g tính ở đúng bandwidth của từng map, λ = 1e-3.
    print(f"\n[2b] g tại γ* của từng feature map (λ = 1e-3)")
    per_map = []
    for name, K in maps.items():
        Km = _unit_diag(K)
        gam = matched[name]
        K_r = _unit_diag(rbf_kernel(A, gamma=gam))
        g_f = geometric_difference(Km, K_r, 1e-3)
        g_b = geometric_difference(K_r, Km, 1e-3)
        per_map.append({"Feature map": name, "Matched gamma": round(float(gam), 3),
                        "g(map || RBF)": round(g_f, 2),
                        "g(RBF || map)": round(g_b, 2), "lambda": "1e-03"})
        print(f"    {name:20s} γ*={gam:5.3f}  g(map‖RBF)={g_f:6.2f}  "
              f"g(RBF‖map)={g_b:6.2f}")
    pd.DataFrame(per_map).to_csv(
        config.RESULTS_DIR / "geometric_difference_by_map.csv", index=False)

    # ------------------------------------------------ điều kiện hoá theo γ
    # Bốn con số trong paper (8.3e4 / 3.2e6 / 4.0e3, và các tỉ số 21×, 39×,
    # 4.4×) đều quy về bảng này; điều kiện hoá đơn điệu theo bandwidth.
    print(f"\n[3] Condition number theo bandwidth")
    cond_q = kernel_diagnostics(maps["Full (RY + ZZ)"])["condition_number"]
    cond_rows = [{"Kernel": "Quantum fidelity", "gamma": "—",
                  "Condition number": cond_q,
                  "Quantum / RBF ratio": 1.0,
                  "Note": "đo trên Gram 145×145"}]
    for label, gam in [("gamma_scale", gamma_scale),
                       ("matched", g_full), ("tuned (gamma=2.0)", 2.0)]:
        d = kernel_diagnostics(rbf_kernel(A, gamma=gam))
        cond_rows.append({"Kernel": "RBF", "gamma": label,
                          "Condition number": d["condition_number"],
                          "Quantum / RBF ratio": round(
                              float(cond_q / d["condition_number"]), 2),
                          "Frac off-diagonal < 0.01": d["frac_offdiag_below_0.01"],
                          "Frac off-diagonal < 0.05": d["frac_offdiag_below_0.05"],
                          "Note": f"gamma={gam:.3f}"})
        print(f"    RBF {label:20s} γ={gam:5.3f}  cond {d['condition_number']:.2e}  "
              f"(quantum/đây = {cond_q/d['condition_number']:.1f}×)  "
              f"<0.01: {d['frac_offdiag_below_0.01']*100:.1f}%")
    pd.DataFrame(cond_rows).to_csv(
        config.RESULTS_DIR / "conditioning_results.csv", index=False)

    print(f"\nXong. Kết quả ghi vào {config.RESULTS_DIR}")


if __name__ == "__main__":
    main()
