"""Package thực nghiệm QSVM trên bộ dữ liệu Sonar.

Cấu trúc:
    config          hằng số, seed, lưới tuning
    data            tải dữ liệu, mã hoá nhãn, chia tập
    preprocessing   scaler, PCA, biến đổi góc
    quantum_kernel  mạch, state-vector caching, Gram matrix
    models          SVM cổ điển và QSVM (cùng interface)
    evaluation      metrics, CV, nested CV, kiểm định
"""

__version__ = "1.0.0"
