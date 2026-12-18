"""Chuẩn hoá, giảm chiều và biến đổi sang góc quay.

Nguyên tắc bất di bất dịch: mọi bộ biến đổi chỉ được `fit` trên dữ liệu huấn luyện
của fold hiện tại. Class `Preprocessor` gói cả ba bước để không thể vô tình fit
trên tập test.
"""

from dataclasses import dataclass, field

import numpy as np
from sklearn.decomposition import PCA
from sklearn.preprocessing import MinMaxScaler, StandardScaler

from . import config


@dataclass
class Preprocessor:
    """StandardScaler -> PCA(k) -> MinMaxScaler([0, alpha*pi])."""
    n_components: int = config.N_QUBITS
    alpha: float = 1.0                 # biên độ góc, tính theo bội số của pi
    seed: int = config.RANDOM_STATE
    scaler: StandardScaler = field(default=None, init=False)
    pca: PCA = field(default=None, init=False)
    angle: MinMaxScaler = field(default=None, init=False)

    def fit(self, X_train_raw):
        self.scaler = StandardScaler().fit(X_train_raw)
        Z = self.scaler.transform(X_train_raw)
        self.pca = PCA(n_components=self.n_components, random_state=self.seed).fit(Z)
        P = self.pca.transform(Z)
        self.angle = MinMaxScaler((0, self.alpha * np.pi)).fit(P)
        return self

    def transform(self, X_raw):
        return self.angle.transform(self.pca.transform(self.scaler.transform(X_raw)))

    def fit_transform(self, X_train_raw):
        return self.fit(X_train_raw).transform(X_train_raw)

    @property
    def explained_variance_pct(self) -> float:
        return float(self.pca.explained_variance_ratio_.sum() * 100)


def gamma_scale_of(X) -> float:
    """gamma = 'scale' mà sklearn dùng cho kernel RBF: 1 / (n_features * var(X)).

    Đây là công thức của sklearn (`sklearn.svm.SVC`, gamma='scale'), áp trên
    đúng mảng được đưa vào SVC. Với không gian 6-D angle-scaled của Sonar, giá
    trị này là 0.39 — con số được trích trong paper khi so với γ = 2.0 mà lưới
    tuning chọn.

    Hàm này thay cho một property `Preprocessor.gamma_scale` trước đây: property
    đó tính PCA trên một hàng zero (vô nghĩa) rồi trả về 1/n_components, tức
    không phải gamma của sklearn, và không được dùng ở đâu.
    """
    X = np.asarray(X, dtype=float)
    return float(1.0 / (X.shape[1] * X.var()))


def fit_for_fold(X_train_raw, X_apply_list, n_components=config.N_QUBITS,
                 alpha=1.0, seed=config.RANDOM_STATE):
    """Fit một Preprocessor trên fold-train rồi áp dụng cho danh sách tập.

    Dùng trong cross-validation: mỗi fold phải có bộ biến đổi riêng, nếu không
    fold-validation sẽ rò rỉ vào scaler/PCA.
    """
    prep = Preprocessor(n_components=n_components, alpha=alpha, seed=seed)
    prep.fit(X_train_raw)
    return prep, [prep.transform(X) for X in X_apply_list]


def out_of_range_report(X_angle, alpha=1.0) -> dict:
    """Đếm số giá trị vượt [0, alpha*pi] khi áp biến đổi của train lên test.

    R_Y(theta) tuần hoàn trên R nên vượt biên không phá mạch, nhưng cần báo cáo
    để minh bạch về drift thống kê giữa train và test.
    """
    hi = alpha * np.pi
    flat = X_angle.ravel()
    oob = (flat < 0) | (flat > hi)
    return {
        "n_out_of_range": int(oob.sum()),
        "n_total": int(flat.size),
        "min": round(float(flat.min()), 4),
        "max": round(float(flat.max()), 4),
        "upper_bound": round(float(hi), 4),
    }
