"""Mốc đọc cho CKA = 0.89: kernel cổ điển khớp RBF tốt đến đâu?

Báo cáo nói "quantum kernel gần một RBF ở gamma ≈ 1.3, CKA = 0.89". Nhưng 0.89
chỉ có nghĩa nếu biết một kernel cổ điển khác — Laplacian, polynomial — khớp
RBF tốt nhất ở mức nào. Module này fit một RBF vào Gram của từng kernel cổ điển
(chỉ dùng Gram train, không dùng nhãn), theo đúng cách đã làm cho quantum, rồi
báo CKA, tương quan ngoài đường chéo và RMSE.

Chạy:  python -m sonar_qsvm.cka_benchmark
Xuất:  results/cka_benchmark.csv
"""

import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import polynomial_kernel, rbf_kernel
from sklearn.preprocessing import MinMaxScaler, StandardScaler

from . import config, data
from .bandwidth import _unit_diag, geometric_difference
from .full_dim import laplacian_kernel
from .models import bandwidth_matched_rbf
from .preprocessing import Preprocessor, gamma_scale_of
from .quantum_kernel import gram, states

GAMMA_6D = np.geomspace(0.02, 20.0, 300)
GAMMA_60D = np.geomspace(1e-4, 0.5, 300)


def _row(name, K, A, grid, note):
    g, c = bandwidth_matched_rbf(K, A, gamma_grid=grid)
    K_r = rbf_kernel(A, gamma=g)
    off = ~np.eye(len(A), dtype=bool)
    corr = float(np.corrcoef(K[off], K_r[off])[0, 1])
    rmse = float(np.sqrt(np.mean((K[off] - K_r[off]) ** 2)))
    print(f"  {name:32s} gamma*={g:7.4f}  CKA={c:.4f}  "
          f"corr={corr:.3f}  RMSE={rmse:.4f}")
    return {"Kernel": name, "Best RBF gamma": round(float(g), 4),
            "CKA": round(float(c), 4), "Correlation": round(corr, 4),
            "RMSE": round(rmse, 4), "Note": note}


def main():
    print(config.SEP)
    print("  CKA BENCHMARK: KERNEL CỔ ĐIỂN vs RBF KHỚP NHẤT")
    print(config.SEP)

    X, y = data.load_raw()
    split = data.make_split(X, y)
    Xr = split.X_train_raw

    # 6-D cho quantum
    p6 = Preprocessor().fit(Xr)
    A6 = p6.transform(Xr)
    Kq = gram(states(A6))

    # 60-D cho Laplacian / polynomial
    s60 = StandardScaler().fit(Xr)
    a60 = MinMaxScaler((0, np.pi)).fit(s60.transform(Xr))
    A60 = a60.transform(s60.transform(Xr))
    g60 = gamma_scale_of(A60)

    # Laplacian: dùng gamma đã chọn trong bảng 60-D (0.02) và một gamma giữa (0.1)
    Klap = laplacian_kernel(A60, A60, 0.02)
    Klap2 = laplacian_kernel(A60, A60, 0.1)
    # Polynomial d=3: gamma đã chọn trong bảng tuned (0.01)
    Kpoly = polynomial_kernel(A60, degree=3, gamma=0.01, coef0=0.0)

    # Hiệu chuẩn g: RBF–RBF ở hai bandwidth và RBF–Laplacian
    K13 = _unit_diag(rbf_kernel(A6, gamma=1.3))
    K10 = _unit_diag(rbf_kernel(A6, gamma=1.0))
    K20 = _unit_diag(rbf_kernel(A6, gamma=2.0))
    L02 = _unit_diag(laplacian_kernel(A60, A60, 0.02))
    g_rows = []
    for name, K1, K2 in [
        ("RBF1.3 || RBF1.0", K13, K10),
        ("RBF1.0 || RBF1.3", K10, K13),
        ("RBF1.3 || RBF2.0", K13, K20),
        ("RBF2.0 || RBF1.3", K20, K13),
        ("RBF1.3 || Laplacian0.02", K13, L02),
        ("Laplacian0.02 || RBF1.3", L02, K13),
    ]:
        g_rows.append({
            "Comparison": name,
            "g at lambda=1e-3": round(float(geometric_difference(K1, K2, 1e-3)), 2),
        })
    pd.DataFrame(g_rows).to_csv(
        config.RESULTS_DIR / "geometric_benchmark.csv", index=False)

    rows = [
        _row("Quantum 6-D (full map)", Kq, A6, GAMMA_6D,
             "đo trên 145 mẫu train; giống Bảng 4.7"),
        _row("Laplacian 60-D (gamma=0.02)", Klap, A60, GAMMA_60D,
             "cấu hình flat CV được chọn trong full_dim_results.csv"),
        _row("Laplacian 60-D (gamma=0.10)", Klap2, A60, GAMMA_60D,
             "kiểm tra độ nhạy theo gamma của Laplacian"),
        _row("Polynomial 60-D (d=3, gamma=0.01)", Kpoly, A60, GAMMA_60D,
             "cấu hình tuned trong full_dim_results.csv"),
        _row("RBF 60-D (gamma=scale) — sanity", rbf_kernel(A60, gamma=g60),
             A60, GAMMA_60D, "CKA với chính nó phải xấp xỉ 1"),
    ]
    pd.DataFrame(rows).to_csv(
        config.RESULTS_DIR / "cka_benchmark.csv", index=False)
    print(f"Xong. Kết quả ghi vào {config.RESULTS_DIR}")


if __name__ == "__main__":
    main()
