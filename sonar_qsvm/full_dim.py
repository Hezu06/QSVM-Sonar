"""Baseline 60 chiều: χ² và Laplacian (hai họ kernel chuẩn cho dữ liệu histogram).

Vì sao cần module này: 60 đặc trưng của Sonar là năng lượng tích phân trong các dải
tần — không âm, tổng xấp xỉ 1. Với dữ liệu dạng histogram, RBF-L2 không phải lựa
chọn tự nhiên; χ² và Laplacian (L1) là chuẩn trong literature. Nếu không đưa hai
kernel này vào, mọi so sánh "quantum vs classical" chỉ so với một baseline cổ điển
kém phù hợp về mặt hình học — đó là lỗi chọn baseline.

Module báo cáo cả flat-grid CV và nested CV, vì flat-grid đã được chứng minh là
lạc quan (xem run_main mục [6]). Holdout được báo riêng và không dùng để xếp hạng.

Chạy:  python -m sonar_qsvm.full_dim
Xuất:  results/full_dim_results.csv
"""

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score
from sklearn.model_selection import StratifiedKFold
from sklearn.svm import SVC

from . import config, data, evaluation
from .preprocessing import MinMaxScaler, Preprocessor, StandardScaler

# ---------------------------------------------------------------- kernels

def chi2_kernel(A, B, gamma):
    """exp(-gamma * sum (a-b)^2 / (a+b)) — kernel chuẩn cho histogram."""
    S = A[:, None, :] + B[None, :, :]
    D = A[:, None, :] - B[None, :, :]
    with np.errstate(divide="ignore", invalid="ignore"):
        r = np.where(S > 0, D**2 / S, 0.0)
    return np.exp(-gamma * r.sum(axis=2))


def laplacian_kernel(A, B, gamma):
    """exp(-gamma * ||a-b||_1)."""
    return np.exp(-gamma * np.abs(A[:, None, :] - B[None, :, :]).sum(axis=2))


KERNELS = {
    "chi2": (chi2_kernel, [5, 10, 20, 50, 100], [1, 2, 5, 10]),
    "laplacian": (laplacian_kernel, [0.02, 0.05, 0.1, 0.2, 0.5], [1, 2, 5, 10]),
}


def _prepare(A_raw, B_raw, hist):
    """Chuẩn hoá: L1-normalise cho χ², StandardScaler+MinMax cho Laplacian."""
    if hist:
        return (A_raw / A_raw.sum(axis=1, keepdims=True),
                B_raw / B_raw.sum(axis=1, keepdims=True))
    s = StandardScaler().fit(A_raw)
    a = MinMaxScaler((0, np.pi)).fit(s.transform(A_raw))
    return a.transform(s.transform(A_raw)), a.transform(s.transform(B_raw))


def flat_cv(split, folds, name):
    """Trả về (mean, std, [mọi cấu hình đồng hạng cao nhất]).

    Nhiều tổ hợp (gamma, C) cho cùng CV vì accuracy lượng tử hoá theo bội 1/29.
    Danh sách đồng hạng được trả về đầy đủ để phần báo cáo không phải chọn một
    cấu hình tuỳ ý — chọn cấu hình nào cũng làm thay đổi holdout.
    """
    fn, gammas, Cs = KERNELS[name]
    hist = name == "chi2"
    scored = []
    for g in gammas:
        for C in Cs:
            accs = []
            for tr, va in folds:
                A, B = _prepare(split.X_train_raw[tr], split.X_train_raw[va], hist)
                accs.append(accuracy_score(
                    split.y_train[va],
                    SVC(kernel="precomputed", C=C).fit(
                        fn(A, A, g), split.y_train[tr]).predict(fn(B, A, g))))
            scored.append((float(np.mean(accs)), float(np.std(accs)), g, C))
    scored.sort(key=lambda r: (-r[0], r[1]))
    top_mean, top_std = scored[0][0], scored[0][1]
    tied = [(g, C) for m, s, g, C in scored if abs(m - top_mean) < 1e-12]
    return top_mean, top_std, tied


def nested_cv(split, name):
    fn, gammas, Cs = KERNELS[name]
    hist = name == "chi2"
    outer = StratifiedKFold(config.N_SPLITS, shuffle=True,
                            random_state=config.RANDOM_STATE)
    inner = StratifiedKFold(config.INNER_SPLITS, shuffle=True,
                            random_state=config.INNER_SEED)
    scores = []
    for tr, va in outer.split(split.X_train_raw, split.y_train):
        A, B = _prepare(split.X_train_raw[tr], split.X_train_raw[va], hist)
        yt, yv = split.y_train[tr], split.y_train[va]
        # kernel của các inner fold: tính một lần cho mỗi gamma
        best = (-1, None)
        for g in gammas:
            K_A = fn(A, A, g)
            inner_items = []
            for itr, iva in inner.split(K_A, yt):
                inner_items.append((K_A[np.ix_(itr, itr)],
                                    K_A[np.ix_(iva, itr)], itr, iva))
            for C in Cs:
                accs = [accuracy_score(yt[iva],
                                       SVC(kernel="precomputed", C=C).fit(
                                           K_tr, yt[itr]).predict(K_va))
                        for K_tr, K_va, itr, iva in inner_items]
                m = float(np.mean(accs))
                if m > best[0]:
                    best = (m, (g, C))
        g, C = best[1]
        scores.append(accuracy_score(
            yv, SVC(kernel="precomputed", C=C).fit(
                fn(A, A, g), yt).predict(fn(B, A, g))) * 100)
    return float(np.mean(scores)), float(np.std(scores)), scores


def holdout(split, name, g, C):
    fn, _, _ = KERNELS[name]
    hist = name == "chi2"
    A, B = _prepare(split.X_train_raw, split.X_test_raw, hist)
    pred = SVC(kernel="precomputed", C=C).fit(
        fn(A, A, g), split.y_train).predict(fn(B, A, g))
    return evaluation.score_all(split.y_test, pred)


# ------------------------------------------------- hàm kernel của sklearn, 60-D
# Bảng full-dimensional trong paper còn có các hàng RBF / Polynomial / Linear
# trên đủ 60 đặc trưng. Các hàng đó trước đây không có artifact nào sinh ra;
# phần dưới sinh chúng để mọi ô của bảng đều truy được về CSV.

SK_GRIDS = {
    "rbf": (lambda C, g: (C, g), [(C, g) for C in config.RBF_C_GRID
                                  for g in config.RBF_GAMMA_GRID_60D], "rbf"),
    "poly3": (lambda C, g: (C, g), [(C, g) for C in config.POLY_C_GRID
                                    for g in config.POLY_GAMMA_GRID_60D], "poly"),
    "linear": (lambda C, g: (C,), [(C, None) for C in config.LINEAR_C_GRID],
               "linear"),
}


def _sk_prep(A_raw, B_raw, angle):
    """'standard' = StandardScaler; 'angle' = StandardScaler + MinMax([0, pi])."""
    s = StandardScaler().fit(A_raw)
    A, B = s.transform(A_raw), s.transform(B_raw)
    if angle:
        m = MinMaxScaler((0, np.pi)).fit(A)
        A, B = m.transform(A), m.transform(B)
    return A, B


def _sk_params(kind, C, g):
    if kind == "rbf":
        return dict(kernel="rbf", C=C, gamma=g)
    if kind == "poly3":
        return dict(kernel="poly", degree=3, C=C, gamma=g, coef0=0.0)
    return dict(kernel="linear", C=C)


def sklearn_60d(split, folds):
    """RBF / Polynomial(d=3) / Linear trên 60 đặc trưng.

    Với mỗi họ, báo cáo BA cơ sở trên cùng một dòng để thấy rõ cái giá của việc
    chọn tham số:

    - ``default``: tham số mặc định của sklearn (không tune). Đây là những con số
      đầu tiên ta có, và chúng thấp hơn cơ sở tuned 2–3 điểm ở cột CV.
    - ``tuned``  : chọn trên lưới của config, cùng ngân sách với 6-D.
    - ``nested`` : chọn bên trong từng outer fold — cơ sở so sánh được với
      χ²/Laplacian ở bảng trên.

    Hai kiểu chuẩn hoá: ``standardized`` (chỉ StandardScaler) và ``angle``
    (thêm MinMax [0, pi], cùng không gian với χ²/Laplacian).
    """
    outer = StratifiedKFold(config.N_SPLITS, shuffle=True,
                            random_state=config.RANDOM_STATE)
    inner = StratifiedKFold(config.INNER_SPLITS, shuffle=True,
                            random_state=config.INNER_SEED)

    def fit_score(par, angle, tr, va):
        A, B = _sk_prep(split.X_train_raw[tr], split.X_train_raw[va], angle)
        return accuracy_score(split.y_train[va],
                              SVC(**par).fit(A, split.y_train[tr]).predict(B))

    rows = []
    for label, kind, angle in [
        ("Polynomial (d=3)", "poly3", True),
        ("RBF", "rbf", True),
        ("RBF", "rbf", False),
        ("Polynomial (d=3)", "poly3", False),
        ("Linear", "linear", False),
    ]:
        _, grid, _ = SK_GRIDS[kind]
        if kind == "poly3":
            default = dict(kernel="poly", degree=3)      # mặc định sklearn
        elif kind == "rbf":
            default = dict(kernel="rbf")
        else:
            default = dict(kernel="linear")

        def_cv = float(np.mean([fit_score(default, angle, tr, va)
                                for tr, va in folds]))
        A, B = _sk_prep(split.X_train_raw, split.X_test_raw, angle)
        def_ho = evaluation.score_all(
            split.y_test,
            SVC(**default).fit(A, split.y_train).predict(B))["accuracy"]

        accs = {p: [fit_score(_sk_params(kind, *p), angle, tr, va) for tr, va in folds]
                for p in grid}
        flat_mean = max(float(np.mean(v)) for v in accs.values())
        tied = [p for p, v in accs.items() if abs(float(np.mean(v)) - flat_mean) < 1e-12]
        best = tied[0]
        tuned_ho = evaluation.score_all(
            split.y_test,
            SVC(**_sk_params(kind, *best)).fit(A, split.y_train).predict(B))["accuracy"]

        nest = []
        picks = []
        for tr, va in outer.split(split.X_train_raw, split.y_train):
            A_in, _ = _sk_prep(split.X_train_raw[tr], split.X_train_raw[tr], angle)
            inner_scores = {}
            for p in grid:
                s = []
                for it, iv in inner.split(A_in, split.y_train[tr]):
                    s.append(accuracy_score(
                        split.y_train[iv],
                        SVC(**_sk_params(kind, *p)).fit(
                            A_in[it], split.y_train[tr][it]).predict(A_in[iv])))
                inner_scores[p] = float(np.mean(s))
            top = max(inner_scores.values())
            pick = [p for p, v in inner_scores.items() if abs(v - top) < 1e-12][0]
            picks.append(pick)
            nest.append(fit_score(_sk_params(kind, *pick), angle, tr, va) * 100)

        g = lambda p: f"C={p[0]},g={p[1]}" if p[1] is not None else f"C={p[0]}"
        rows.append({
            "Kernel": label,
            "Input": "60-D, angle-scaled" if angle else "60-D, standardized",
            "Flat CV default (%)": round(def_cv * 100, 2),
            "Flat CV tuned (%)": round(flat_mean * 100, 2),
            "Nested CV tuned (%)": round(float(np.mean(nest)), 2),
            "Nested CV tuned sd (%)": round(float(np.std(nest)), 2),
            "Holdout default (%)": round(def_ho, 2),
            "Holdout tuned (%)": round(tuned_ho, 2),
            "Selected": g(best),
            "Tied configs": "; ".join(g(p) for p in tied),
        })
        print(f"    {label:18s} {'angle' if angle else 'standard':9s} "
              f"flat {def_cv*100:6.2f}->{flat_mean*100:6.2f}  "
              f"nested {np.mean(nest):6.2f}  holdout {def_ho:6.2f}/{tuned_ho:6.2f}  "
              f"cfg={g(best)}  ties={len(tied)}")
    return rows


def main():
    print(config.SEP)
    print("  BASELINE 60 CHIỀU (χ², Laplacian) — KHÔNG PCA")
    print(config.SEP)

    X, y = data.load_raw()
    split = data.make_split(X, y)
    folds = evaluation.make_folds(split.y_train)

    rows = []
    for name in ["chi2", "laplacian"]:
        label = "χ² (60-D histogram)" if name == "chi2" else "Laplacian L1 (60-D, angle-scaled)"
        flat_mean, flat_std, tied = flat_cv(split, folds, name)
        nest_mean, nest_std, _ = nested_cv(split, name)
        # holdout cho MỌI cấu hình đồng hạng, để thấy độ phân tán do tie-break
        ho_pairs = [(cfg, holdout(split, name, *cfg)["accuracy"]) for cfg in tied]
        ho_min = min(h for _, h in ho_pairs)
        ho_max = max(h for _, h in ho_pairs)
        # báo cáo cấu hình đầu tiên theo thứ tự lưới (quy ước, không chọn theo holdout)
        base_cfg = tied[0]
        ho = dict(ho_pairs)[base_cfg]
        rows.append({
            "Kernel": label,
            "Input": "60-D histogram" if name == "chi2" else "60-D, angle-scaled",
            "Flat CV (%)": round(flat_mean * 100, 2),
            "Nested CV (%)": round(nest_mean, 2),
            "Nested Std (%)": round(nest_std, 2),
            "Holdout (%)": ho,
            "Holdout range across ties (%)": f"{ho_min:.2f}–{ho_max:.2f}",
            "Selected": f"({base_cfg[0]}, {base_cfg[1]})",
            "Tied configs": "; ".join(f"({g},{C})" for g, C in tied),
        })
        print(f"    {label:34s} flat {flat_mean*100:6.2f}  "
              f"nested {nest_mean:6.2f} ± {nest_std:4.2f}  "
              f"holdout {ho:.2f} (range {ho_min:.2f}–{ho_max:.2f} over "
              f"{len(tied)} tied configs)")
        print(f"      tied: {tied}")

    rows += sklearn_60d(split, folds)

    pd.DataFrame(rows).to_csv(
        config.RESULTS_DIR / "full_dim_results.csv", index=False)
    print(f"\nLưu ý: holdout chỉ để tham khảo; xếp hạng dùng nested CV.")
    print(f"Xong. Kết quả ghi vào {config.RESULTS_DIR}")


if __name__ == "__main__":
    main()
