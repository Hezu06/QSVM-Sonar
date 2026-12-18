"""Bọc SVM cổ điển và QSVM về cùng một interface.

Nhờ vậy `evaluation.py` không cần biết model nào là lượng tử: mỗi model tự khai
báo cần features thường hay ma trận precomputed.
"""

from dataclasses import dataclass

import numpy as np
from sklearn.svm import SVC

from . import config


@dataclass
class ModelSpec:
    """Mô tả một cấu hình model, đủ để dựng lại SVC."""
    name: str
    kernel: str            # 'linear' | 'poly' | 'rbf' | 'precomputed'
    params: dict
    uses_kernel_matrix: bool = False

    def build(self) -> SVC:
        return SVC(kernel=self.kernel, random_state=config.RANDOM_STATE,
                   **self.params)


# --------------------------------------------------------------- cấu hình cố định
def primary_models(c: float = 1.0) -> list[ModelSpec]:
    """Bộ so sánh chính: bốn họ kernel ở cùng một C.

    Đây là so sánh "tham số mặc định": classical chạy ở default của thư viện,
    quantum được khảo sát thêm trên lưới C. Báo cáo phải nêu rõ điều này.
    """
    return [
        ModelSpec("Linear SVM", "linear", {"C": c}),
        ModelSpec("Polynomial SVM (d=3)", "poly",
                  {"degree": 3, "gamma": "scale", "coef0": 0.0, "C": c}),
        ModelSpec("Gaussian RBF SVM", "rbf", {"gamma": "scale", "C": c}),
        ModelSpec("Quantum Kernel SVM", "precomputed", {"C": c},
                  uses_kernel_matrix=True),
    ]


def quantum_variants() -> list[ModelSpec]:
    """QSVM ở các C khác nhau, gồm C=2.0 là biến thể khảo sát."""
    return [ModelSpec(f"Quantum Kernel SVM (C={c})", "precomputed", {"C": c},
                      uses_kernel_matrix=True)
            for c in config.C_GRID_FIXED]


# --------------------------------------------------------------- lưới tuning
def rbf_grid() -> list[dict]:
    return [{"C": c, "gamma": g}
            for c in config.RBF_C_GRID for g in config.RBF_GAMMA_GRID]


def poly_grid() -> list[dict]:
    return [{"degree": d, "C": c, "gamma": g, "coef0": 0.0}
            for d in config.POLY_DEGREE_GRID
            for c in config.POLY_C_GRID
            for g in config.POLY_GAMMA_GRID]


def linear_grid() -> list[dict]:
    return [{"C": c} for c in config.LINEAR_C_GRID]


def quantum_grid() -> list[dict]:
    return [{"C": c} for c in config.QUANTUM_C_GRID]


# --------------------------------------------------------------- fit/predict
def fit_predict(spec: ModelSpec, X_train, y_train, X_test):
    """Huấn luyện và dự đoán, trả về (y_pred, clf)."""
    clf = spec.build().fit(X_train, y_train)
    return clf.predict(X_test), clf


def fit_predict_kernel(spec: ModelSpec, K_train, y_train, K_test):
    clf = spec.build().fit(K_train, y_train)
    return clf.predict(K_test), clf


def bandwidth_matched_rbf(K_quantum: np.ndarray, X_angle: np.ndarray,
                          gamma_grid=None) -> tuple[float, float]:
    """Tìm gamma để RBF gần nhất với quantum kernel theo CKA.

    Đây là phép so sánh nhất quán nhất khi muốn hỏi "quantum kernel có làm được
    gì mà một RBF ở cùng bandwidth không làm được?". Việc fit chỉ dùng Gram
    matrix của tập train, không dùng nhãn.
    """
    from sklearn.metrics.pairwise import rbf_kernel

    grid = gamma_grid if gamma_grid is not None else np.linspace(0.05, 4.0, 200)
    n = len(K_quantum)
    H = np.eye(n) - np.ones((n, n)) / n

    def cka(A, B):
        Ac, Bc = H @ A @ H, H @ B @ H
        denom = np.sqrt(np.sum(Ac * Ac) * np.sum(Bc * Bc))
        return float(np.sum(Ac * Bc) / denom) if denom > 0 else 0.0

    best_g, best_c = None, -2.0
    for g in grid:
        c = cka(K_quantum, rbf_kernel(X_angle, gamma=g))
        if c > best_c:
            best_g, best_c = float(g), c
    return best_g, best_c
