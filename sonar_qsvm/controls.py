"""Hai đối chứng phụ mà paper trích nhưng chưa có artifact.

1. **Input scaling, 6 thành phần chính, KHÔNG MinMax.** Paper nói rằng việc áp
   MinMax([0, π]) lên các PC cho classical là một lựa chọn có giá: trên PC chưa
   scale, RBF mặc định đạt 80.95% thay vì 77.78%, còn polynomial bậc 3 rơi từ
   84.13% xuống 76.19%. Không module nào trong package từng chạy cấu hình đó.

2. **Tốc độ mô phỏng.** Paper báo circuits/giây và thời gian dựng kernel đầy đủ,
   nhưng không có harness nào trong package đo chúng.

Chạy:  python -m sonar_qsvm.controls
Xuất:  results/input_scaling_results.csv
       results/timing_results.csv
"""

import time

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score
from sklearn.svm import SVC

from . import config, data, evaluation
from .preprocessing import Preprocessor
from .quantum_kernel import gram, states


def input_scaling(split, folds):
    """6 PC, chỉ StandardScaler — bỏ bước MinMax([0, pi])."""
    print("\n[A] 6 PC không MinMax (chỉ StandardScaler)")
    rows = []
    for label, params in [
        ("RBF (default)", dict(kernel="rbf")),
        ("Polynomial d=3 (default)", dict(kernel="poly", degree=3)),
    ]:
        accs = []
        for tr, va in folds:
            prep = Preprocessor().fit(split.X_train_raw[tr])
            A = prep.pca.transform(prep.scaler.transform(split.X_train_raw[tr]))
            B = prep.pca.transform(prep.scaler.transform(split.X_train_raw[va]))
            accs.append(accuracy_score(
                split.y_train[va],
                SVC(**params).fit(A, split.y_train[tr]).predict(B)) * 100)
        ho_prep = Preprocessor().fit(split.X_train_raw)
        A = ho_prep.pca.transform(ho_prep.scaler.transform(split.X_train_raw))
        B = ho_prep.pca.transform(ho_prep.scaler.transform(split.X_test_raw))
        ho = evaluation.score_all(
            split.y_test, SVC(**params).fit(A, split.y_train).predict(B))["accuracy"]
        rows.append({"Model": label, "Scaling": "StandardScaler only (no MinMax)",
                     "CV (%)": round(float(np.mean(accs)), 2),
                     "CV SD (%)": round(float(np.std(accs)), 2),
                     "Holdout (%)": ho})
        print(f"    {label:28s} CV {np.mean(accs):6.2f} ± {np.std(accs):4.2f}  "
              f"holdout {ho:6.2f}")
    pd.DataFrame(rows).to_csv(
        config.RESULTS_DIR / "input_scaling_results.csv", index=False)


def timing(split, n_samples=200):
    """Đo tốc độ mô phỏng và thời gian dựng kernel đầy đủ."""
    print("\n[B] Tốc độ mô phỏng (state-vector caching)")
    prep = Preprocessor().fit(split.X_train_raw)
    A = prep.transform(split.X_train_raw)[:n_samples]

    n = len(A)
    # Năm lần độc lập: một con số duy nhất trên máy có tải là không tái lập được,
    # và paper trước đây trích hai khoảng khác nhau từ hai phiên khác nhau.
    t_states_all, t_cache_all = [], []
    for _ in range(5):
        t0 = time.perf_counter()
        S = states(A)
        t_states_all.append(time.perf_counter() - t0)
        t0 = time.perf_counter()
        gram(S)
        t_cache_all.append(time.perf_counter() - t0)
    t_states = float(np.median(t_states_all))
    t_cache = float(np.median(t_cache_all))

    # Đường "ngây thơ": mỗi cặp mẫu chạy hai mạch rồi lấy |<a|b>|^2.
    # Nó chậm hơn đúng bằng số cặp so với việc tính mỗi trạng thái một lần.
    # Naive: 2 mạch cho mỗi cặp. Cached: mỗi trạng thái một lần + một phép nhân
    # ma trận. So sánh phải tính CẢ thời gian dựng state ở nhánh cached, vì đó là
    # chi phí bắt buộc của cả hai nhánh.
    naive_per_pair = 2 * t_states / n
    t_naive = naive_per_pair * n * (n - 1) / 2
    t_cached_total = t_states + t_cache

    rows = [
        {"Quantity": "samples simulated", "Value": n},
        {"Quantity": "repetitions", "Value": 5},
        {"Quantity": "state-vector time, median (s)", "Value": round(t_states, 3)},
        {"Quantity": "state-vector time, min-max (s)",
         "Value": f"{min(t_states_all):.3f}-{max(t_states_all):.3f}"},
        {"Quantity": "circuits per second (median)", "Value": round(n / t_states, 1)},
        {"Quantity": "cached kernel time, median (s)", "Value": round(t_cache, 4)},
        {"Quantity": "cached total incl. states (s)", "Value": round(t_cached_total, 3)},
        {"Quantity": "naive pairwise estimate (s)", "Value": round(t_naive, 1)},
        {"Quantity": "speedup factor", "Value": round(t_naive / t_cached_total, 0)},
    ]
    for r in rows:
        print(f"    {r['Quantity']:34s} {r['Value']}")
    pd.DataFrame(rows).to_csv(
        config.RESULTS_DIR / "timing_results.csv", index=False)


def main():
    print(config.SEP)
    print("  ĐỐI CHỨNG PHỤ: input scaling + tốc độ")
    print(config.SEP)
    X, y = data.load_raw()
    split = data.make_split(X, y)
    folds = evaluation.make_folds(split.y_train)
    input_scaling(split, folds)
    timing(split)
    print(f"\nXong. Kết quả ghi vào {config.RESULTS_DIR}")


if __name__ == "__main__":
    main()
