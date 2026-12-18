"""Metrics, cross-validation, nested CV và các kiểm định thống kê.

Mọi hàm ở đây nhận đúng những gì nó cần và trả về cấu trúc dữ liệu thuần
(dict/list) để `run_*.py` chỉ việc ghi ra CSV/JSON.
"""

import numpy as np
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score)
from sklearn.model_selection import RepeatedStratifiedKFold, StratifiedKFold

from . import config
from .preprocessing import Preprocessor
from .quantum_kernel import gram, states


# ------------------------------------------------------------------ metrics
def score_all(y_true, y_pred) -> dict:
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[-1, 1]).ravel()
    return {
        "accuracy": round(accuracy_score(y_true, y_pred) * 100, 2),
        "macro_f1": round(f1_score(y_true, y_pred, average="macro") * 100, 2),
        "macro_precision": round(precision_score(y_true, y_pred, average="macro") * 100, 2),
        "macro_recall": round(recall_score(y_true, y_pred, average="macro") * 100, 2),
        "true_rock": int(tn), "rock_as_mine": int(fp),
        "mine_as_rock": int(fn), "true_mine": int(tp),
    }


def wilson_interval(n_correct: int, n_total: int, z: float = 1.96) -> tuple:
    """Khoảng tin cậy Wilson cho accuracy — phù hợp hơn normal approx khi n nhỏ."""
    p = n_correct / n_total
    denom = 1 + z**2 / n_total
    centre = (p + z**2 / (2 * n_total)) / denom
    half = z * np.sqrt(p * (1 - p) / n_total + z**2 / (4 * n_total**2)) / denom
    return (round((centre - half) * 100, 1), round((centre + half) * 100, 1))


# ------------------------------------------------------------------ folds
def make_folds(y, n_splits=config.N_SPLITS, seed=config.RANDOM_STATE):
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    return list(skf.split(np.zeros(len(y)), y))


def prepare_fold_data(X_train_raw, y_train, folds, n_components=config.N_QUBITS,
                      alpha=1.0):
    """Với mỗi fold, fit preprocessing riêng rồi tính cả features lẫn kernel.

    Trả về list các dict, mỗi dict chứa đủ dữ liệu để huấn luyện mọi model.
    """
    prepared = []
    for tr, va in folds:
        prep = Preprocessor(n_components=n_components, alpha=alpha)
        prep.fit(X_train_raw[tr])
        A = prep.transform(X_train_raw[tr])
        B = prep.transform(X_train_raw[va])
        S_A = states(A)
        prepared.append({
            "X_tr": A, "X_va": B,
            "y_tr": y_train[tr], "y_va": y_train[va],
            "K_tr": gram(S_A), "K_va": gram(S_A, states(B)),
            "prep": prep,
        })
    return prepared


# ------------------------------------------------------------------ CV
def cv_accuracy(spec, fold_data) -> list[float]:
    accs = []
    for fd in fold_data:
        if spec.uses_kernel_matrix:
            clf = spec.build().fit(fd["K_tr"], fd["y_tr"])
            pred = clf.predict(fd["K_va"])
        else:
            clf = spec.build().fit(fd["X_tr"], fd["y_tr"])
            pred = clf.predict(fd["X_va"])
        accs.append(accuracy_score(fd["y_va"], pred) * 100)
    return accs


def cv_summary(spec, fold_data) -> dict:
    accs = cv_accuracy(spec, fold_data)
    return {
        "model": spec.name,
        "mean": round(float(np.mean(accs)), 2),
        "std": round(float(np.std(accs)), 2),
        "folds": [round(a, 2) for a in accs],
    }


def repeated_cv(fit_fn, y, X_raw, n_repeats=config.N_REPEATS,
                n_splits=config.N_SPLITS, seed=config.RANDOM_STATE):
    """Repeated stratified CV — giảm phụ thuộc vào một lần chia.

    `fit_fn(tr_idx, va_idx) -> accuracy` để hàm này không ràng buộc loại model.
    """
    rskf = RepeatedStratifiedKFold(n_splits=n_splits, n_repeats=n_repeats,
                                   random_state=seed)
    accs = [fit_fn(tr, va) * 100 for tr, va in rskf.split(X_raw, y)]
    return {"mean": round(float(np.mean(accs)), 2),
            "std": round(float(np.std(accs)), 2),
            "n_fits": len(accs)}


# ------------------------------------------------------------------ nested CV
def nested_cv(X_train_raw, y_train, param_grids, select_kernel,
              kernel="rbf", n_components=config.N_QUBITS,
              seed=config.RANDOM_STATE):
    """Nested CV: vòng ngoài chấm điểm, vòng trong chọn siêu tham số.

    Kernel của các fold trong được tính MỘT LẦN cho mỗi outer fold rồi tái dùng
    cho mọi tổ hợp siêu tham số; nếu tính lại theo từng tổ hợp thì chi phí tăng
    gấp bội mà kết quả không đổi (cùng dữ liệu, cùng mạch).
    """
    from sklearn.svm import SVC

    outer = StratifiedKFold(config.N_SPLITS, shuffle=True, random_state=seed)
    inner = StratifiedKFold(config.INNER_SPLITS, shuffle=True,
                            random_state=config.INNER_SEED)
    scores, picks = [], []
    for tr, va in outer.split(X_train_raw, y_train):
        prep = Preprocessor(n_components=n_components)
        prep.fit(X_train_raw[tr])
        A, B = prep.transform(X_train_raw[tr]), prep.transform(X_train_raw[va])
        y_tr, y_va = y_train[tr], y_train[va]

        if select_kernel:
            # kernel của các inner fold: tính một lần
            inner_kernels = []
            for itr, iva in inner.split(A, y_tr):
                S_it = states(A[itr])
                inner_kernels.append((
                    gram(S_it),                  # train-train
                    gram(S_it, states(A[iva])),  # val-train
                    itr, iva,
                ))
            best = _select_cached(inner_kernels, y_tr, param_grids, True,
                                  kernel="precomputed")
            S_a = states(A)
            pred = SVC(kernel="precomputed", random_state=seed, **best).fit(
                gram(S_a), y_tr).predict(gram(S_a, states(B)))
        else:
            inner_splits = [(itr, iva) for itr, iva in inner.split(A, y_tr)]
            best = _select_cached(
                [(None, None, itr, iva) for itr, iva in inner_splits],
                y_tr, param_grids, False, kernel=kernel, X=A)
            # QUAN TRỌNG: refit ở outer phải dùng đúng kernel đã chọn trong inner.
            # Nếu chỉ SVC(**best) thì sklearn mặc định kernel='rbf' và kết quả
            # của polynomial/linear sẽ sai hoàn toàn.
            pred = SVC(kernel=kernel, random_state=seed, **best).fit(
                A, y_tr).predict(B)

        scores.append(accuracy_score(y_va, pred) * 100)
        picks.append(best)
    return {
        "mean": round(float(np.mean(scores)), 2),
        "std": round(float(np.std(scores)), 2),
        "folds": [round(s, 2) for s in scores],
        "picks": [str(p) for p in picks],
    }


def _select_cached(inner_items, y, grid, is_kernel, kernel="rbf", X=None):
    """Chọn siêu tham số trên các inner fold đã chuẩn bị sẵn."""
    from sklearn.svm import SVC

    best_score, best_params = -1.0, grid[0]
    for params in grid:
        accs = []
        for K_tr, K_va, itr, iva in inner_items:
            if is_kernel:
                clf = SVC(kernel="precomputed", **params).fit(K_tr, y[itr])
                pred = clf.predict(K_va)
            else:
                clf = SVC(kernel=kernel, **params).fit(X[itr], y[itr])
                pred = clf.predict(X[iva])
            accs.append(accuracy_score(y[iva], pred))
        m = float(np.mean(accs))
        if m > best_score:
            best_score, best_params = m, params
    return best_params


# ------------------------------------------------------------------ kiểm định
def mcnemar_exact(pred_a, pred_b, y_true) -> dict:
    """McNemar chính xác cho hai classifier trên cùng tập test."""
    from scipy.stats import binomtest

    a, b = pred_a == y_true, pred_b == y_true
    n01, n10 = int(np.sum(a & ~b)), int(np.sum(~a & b))
    p = (float(binomtest(min(n01, n10), n01 + n10, 0.5).pvalue)
         if (n01 + n10) else 1.0)
    return {"only_a_correct": n01, "only_b_correct": n10,
            "p_value": round(p, 4)}


def paired_t(folds_a, folds_b, n_train=None, n_test=None) -> dict:
    """Paired t-test trên các fold — kèm bản hiệu chỉnh Nadeau-Bengio.

    Test thường anti-conservative vì training set của các fold chồng lấn.
    Hệ số hiệu chỉnh: sqrt(1/k + n_test/n_train).
    """
    from scipy import stats

    a, b = np.array(folds_a), np.array(folds_b)
    d = a - b
    k = len(d)
    if k < 2:
        return {}
    t_raw = float(d.mean() / (d.std(ddof=1) / np.sqrt(k)))
    p_raw = float(2 * stats.t.sf(abs(t_raw), k - 1))
    if n_train is None or n_test is None:
        return {"mean_diff_pp": round(float(d.mean()), 2),
                "t_raw": round(t_raw, 3), "p_raw": round(p_raw, 4)}
    factor = np.sqrt(1 / k + n_test / n_train)
    t_corr = float(d.mean() / (d.std(ddof=1) * factor))
    p_corr = float(2 * stats.t.sf(abs(t_corr), k - 1))
    return {"mean_diff_pp": round(float(d.mean()), 2),
            "t_raw": round(t_raw, 3), "p_raw": round(p_raw, 4),
            "t_nadeau_bengio": round(t_corr, 3), "p_nadeau_bengio": round(p_corr, 4)}


def bootstrap_diff(pred_a, pred_b, y_true, n_boot=config.N_BOOTSTRAP,
                   seed=0) -> dict:
    """Bootstrap CI cho chênh lệch accuracy, paired trên từng mẫu."""
    rng = np.random.default_rng(seed)
    a = (pred_a == y_true).astype(float)
    b = (pred_b == y_true).astype(float)
    diffs = np.array([
        a[i].mean() - b[i].mean()
        for i in (rng.integers(0, len(y_true), len(y_true)) for _ in range(n_boot))
    ]) * 100
    p = float(min(1.0, 2 * min((diffs <= 0).mean(), (diffs >= 0).mean())))
    return {"observed_pp": round(float((a.mean() - b.mean()) * 100), 2),
            "ci95": [round(float(np.percentile(diffs, 2.5)), 2),
                     round(float(np.percentile(diffs, 97.5)), 2)],
            "p_value": round(p, 4)}
