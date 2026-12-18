"""Tải dữ liệu Sonar, mã hoá nhãn, chia tập.

Chỉ chịu trách nhiệm về dữ liệu thô. Mọi phép biến đổi (scaler, PCA, góc) nằm ở
`preprocessing.py` để đảm bảo nguyên tắc: dữ liệu được chia TRƯỚC, biến đổi fit SAU.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from . import config


@dataclass
class Split:
    """Một lần chia dữ liệu, giữ cả dạng thô để preprocessing tự fit."""
    X_train_raw: np.ndarray
    X_test_raw: np.ndarray
    y_train: np.ndarray
    y_test: np.ndarray

    def summary(self) -> dict:
        return {
            "n_train": len(self.y_train),
            "n_test": len(self.y_test),
            "train_mine": int((self.y_train == 1).sum()),
            "train_rock": int((self.y_train == -1).sum()),
            "test_mine": int((self.y_test == 1).sum()),
            "test_rock": int((self.y_test == -1).sum()),
        }


def load_raw(path=None) -> tuple[np.ndarray, np.ndarray]:
    """Đọc sonar.csv: 60 cột đầu là đặc trưng, cột cuối là nhãn M/R."""
    path = path or config.DATA_PATH
    df = pd.read_csv(path, header=None)
    X = df.iloc[:, :-1].values.astype(float)
    labels = df.iloc[:, -1].astype(str).str.strip().values
    unknown = set(labels) - set(config.TARGET_NAMES)
    if unknown:
        raise ValueError(f"Nhãn không hợp lệ: {unknown}")
    y = np.array([config.TARGET_NAMES[v] for v in labels], dtype=int)
    return X, y


def make_split(X, y, seed: int = None) -> Split:
    """Chia stratified 70/30 TRÊN DỮ LIỆU THÔ.

    Đây là điểm quan trọng nhất của toàn bộ pipeline: nếu fit scaler/PCA trước khi
    chia thì thông tin của tập test rò rỉ vào quá trình huấn luyện và mọi con số
    đều lạc quan không kiểm soát được.
    """
    seed = config.RANDOM_STATE if seed is None else seed
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=config.TEST_SIZE, random_state=seed, stratify=y
    )
    return Split(X_tr, X_te, y_tr, y_te)


def describe(X, y) -> dict:
    """Thống kê mô tả dùng cho phần bối cảnh của báo cáo."""
    n, d = X.shape
    return {
        "n_samples": n,
        "n_features": d,
        "n_mine": int((y == 1).sum()),
        "n_rock": int((y == -1).sum()),
        "mine_ratio": round(float((y == 1).mean()), 4),
        "feature_min": round(float(X.min()), 4),
        "feature_max": round(float(X.max()), 4),
        "feature_mean": round(float(X.mean()), 4),
        # đặc trưng là năng lượng tích phân theo băng tần => không âm
        "n_negative_values": int((X < 0).sum()),
    }


def order_structure(X, y) -> dict:
    """Kiểm tra cấu trúc thứ tự file (dấu vết aspect-angle khi thu dữ liệu).

    Nếu các mẫu cùng lớp gần nhau trong file cũng gần nhau trong không gian đặc
    trưng, thì random split có thể đặt hai góc nhìn gần trùng nhau ở hai phía —
    đây là hạn chế đã nêu trong báo cáo.
    """
    from scipy.stats import spearmanr

    out = {}
    transitions = int((y[1:] != y[:-1]).sum())
    out["label_transitions"] = transitions
    for name, val in (("mine", 1), ("rock", -1)):
        idx = np.where(y == val)[0]
        Z = X[idx]
        dist = np.linalg.norm(Z[:, None, :] - Z[None, :, :], axis=2)
        iu = np.triu_indices(len(idx), 1)
        gap = np.abs(idx[:, None] - idx[None, :])[iu].astype(float)
        rho, p = spearmanr(gap, dist[iu])
        out[f"{name}_spearman"] = round(float(rho), 4)
        out[f"{name}_pvalue"] = float(p)
    return out
