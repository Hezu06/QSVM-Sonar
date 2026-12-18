"""Kiểm tra độ nhạy: blocked CV (khối liên tiếp theo thứ tự file) vs random CV.

Bối cảnh. Bộ Sonar không có object ID, nhưng thứ tự dòng mang cấu trúc góc nhìn
(aspect angle): trong mỗi lớp, các mẫu gần nhau trong file cũng gần nhau trong
không gian đặc trưng (Spearman rho = 0.27 với lớp M, xem
``results/order_structure_results.csv``). Random 5-fold vì vậy có thể đặt hai
góc nhìn gần trùng nhau ở hai phía train/validation.

Phép thử này chia 145 mẫu train thành 5 khối LIÊN TIẾP theo thứ tự dòng gốc
trong từng lớp: trong mỗi lớp, các mẫu được sắp theo index gốc rồi KFold(5,
shuffle=False) cắt thành 5 đoạn liền nhau; đoạn thứ k của lớp M và lớp R ghép
thành validation fold k. Nhờ vậy mỗi validation fold là một dải liên tục của
quá trình thu dữ liệu (mỗi lớp một dải), thay vì trộn đều toàn bộ file.

Hyperparameter giữ CỐ ĐỊNH ở cấu hình CV-selected trong
``results/baseline_tuning_results.csv`` (với quantum là C đã chọn) — không tune
lại, vì mục tiêu là so sánh phân bố fold chứ không phải chọn mô hình. Random
5-fold dùng đúng seed 42 như bảng baseline, nên cột random phải tái lập đúng
"CV Mean (%)" của bảng đó; script kiểm tra điều này và in ra.

GIỚI HẠN. Đây là kiểm tra độ nhạy, KHÔNG phải giao thức thay thế cho grouped CV.
Không có object/group ID thật, nên blocked CV chỉ xấp xỉ "cùng một lần thu" bằng
vị trí dòng; nó không chứng minh được tính độc lập giữa các mẫu và không thay
đổi kết luận chính của đồ án.

Chạy:  python -m sonar_qsvm.blocked_cv_sensitivity
Xuất:  results/blocked_cv_sensitivity.csv
"""

import ast
import time

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score
from sklearn.model_selection import (KFold, StratifiedKFold,
                                     train_test_split)
from sklearn.svm import SVC

from . import config, data
from .preprocessing import Preprocessor
from .quantum_kernel import gram, states


def _fixed_models():
    """Đọc cấu hình đã chọn bằng CV từ baseline_tuning_results.csv.

    Không hard-code hyperparameter: nếu bảng baseline được tái sinh với lựa chọn
    khác, script này tự dùng lựa chọn mới.
    """
    path = config.RESULTS_DIR / "baseline_tuning_results.csv"
    df = pd.read_csv(path)
    cfg = {row["Family"]: ast.literal_eval(row["Config"])
           for _, row in df.iterrows()}
    return [
        ("Quantum (C only)", "precomputed", cfg["Quantum"]),
        ("RBF tuned (C,gamma)", "rbf", cfg["RBF"]),
        ("Polynomial (d,C,gamma)", "poly", cfg["Polynomial"]),
        ("Linear (C)", "linear", cfg["Linear"]),
    ]


def _original_train_order(X, y, split):
    """Index gốc (0..207) của 145 mẫu train, cùng thứ tự với split.X_train_raw.

    ``data.make_split`` gọi train_test_split trên X, y; gọi lại trên mảng index
    với cùng seed/stratify phải cho đúng permutation đó. Kiểm tra bằng so sánh
    nội dung để không bao giờ âm thầm dùng sai thứ tự.
    """
    idx = np.arange(len(y))
    tr, _ = train_test_split(idx, test_size=config.TEST_SIZE,
                             random_state=config.RANDOM_STATE, stratify=y)
    if not (np.array_equal(X[tr], split.X_train_raw)
            and np.array_equal(y[tr], split.y_train)):
        raise RuntimeError("Không tái lập được thứ tự dòng gốc của tập train")
    return tr


def _blocked_folds(y, orig_index, n_splits=config.N_SPLITS):
    """5 fold, mỗi validation là một khối liên tiếp theo thứ tự file mỗi lớp.

    Trong từng lớp: sắp vị trí theo index gốc rồi KFold(shuffle=False); đoạn
    thứ k của mỗi lớp ghép thành validation fold k. Tương đương
    StratifiedKFold(shuffle=False) trên dữ liệu đã sắp theo (lớp, thứ tự gốc).
    """
    val_pos = [np.empty(0, dtype=int) for _ in range(n_splits)]
    for cls in np.unique(y):
        pos = np.flatnonzero(y == cls)
        pos = pos[np.argsort(orig_index[pos], kind="stable")]
        kf = KFold(n_splits=n_splits, shuffle=False)
        for k, (_, va_local) in enumerate(kf.split(pos.reshape(-1, 1))):
            val_pos[k] = np.concatenate([val_pos[k], pos[va_local]])
    all_pos = np.arange(len(y))
    folds = []
    for k in range(n_splits):
        va = np.sort(val_pos[k])
        folds.append((np.setdiff1d(all_pos, va), va))
    return folds


def _cv_fixed(X_raw, y, folds, kernel, params):
    """CV với hyperparameter cố định; preprocessing fit lại trên từng fold-train."""
    accs = []
    for tr, va in folds:
        prep = Preprocessor().fit(X_raw[tr])
        A = prep.transform(X_raw[tr])
        B = prep.transform(X_raw[va])
        if kernel == "precomputed":
            S_A = states(A)
            pred = SVC(kernel="precomputed", **params).fit(
                gram(S_A), y[tr]).predict(gram(S_A, states(B)))
        else:
            pred = SVC(kernel=kernel, **params).fit(A, y[tr]).predict(B)
        accs.append(accuracy_score(y[va], pred) * 100)
    return accs


def _block_ranges(va, y, orig_index):
    """Mô tả các dải index gốc của một validation fold, theo từng lớp."""
    parts = []
    for cls in np.unique(y):
        idx = np.sort(orig_index[va][y[va] == cls])
        if len(idx):
            parts.append(f"{'M' if cls == 1 else 'R'} {idx.min()}..{idx.max()}")
    return " | ".join(parts)


def main():
    t_start = time.perf_counter()
    print(config.SEP)
    print("  BLOCKED CV SENSITIVITY — khối liên tiếp theo thứ tự file vs random")
    print(config.SEP)

    X, y = data.load_raw()
    split = data.make_split(X, y)
    Xr, yr = split.X_train_raw, split.y_train
    orig = _original_train_order(X, y, split)
    blocked = _blocked_folds(yr, orig)
    random_folds = list(StratifiedKFold(
        config.N_SPLITS, shuffle=True,
        random_state=config.RANDOM_STATE).split(Xr, yr))

    print(f"  {len(yr)} mẫu train ({int((yr == 1).sum())} M / "
          f"{int((yr == -1).sum())} R); so sánh random 5-fold (seed "
          f"{config.RANDOM_STATE}) với blocked 5-fold (không shuffle)")
    print("  Validation của blocked fold (index gốc, mỗi lớp một dải liền):")
    for k, (_, va) in enumerate(blocked):
        print(f"    fold {k}: n={len(va):2d}  {_block_ranges(va, yr, orig)}")
    print()

    models = _fixed_models()
    rows = []
    for name, kernel, params in models:
        rand_acc = _cv_fixed(Xr, yr, random_folds, kernel, params)
        blk_acc = _cv_fixed(Xr, yr, blocked, kernel, params)
        rand_mean = float(np.mean(rand_acc))
        blk_mean = float(np.mean(blk_acc))
        delta = round(blk_mean - rand_mean, 2)
        rows.append({
            "Model": name,
            "Config": str(params),
            "Random CV mean (%)": round(rand_mean, 2),
            "Blocked CV mean (%)": round(blk_mean, 2),
            "Delta (pp, blocked - random)": delta,
            "Random per-fold (%)": str([round(a, 2) for a in rand_acc]),
            "Blocked per-fold (%)": str([round(a, 2) for a in blk_acc]),
        })
        print(f"  {name:26s} {str(params):48s} random {rand_mean:6.2f}  "
              f"blocked {blk_mean:6.2f}  delta {delta:+6.2f} pp")
        print(f"    random folds {[round(a, 2) for a in rand_acc]}")
        print(f"    blocked folds {[round(a, 2) for a in blk_acc]}", flush=True)

    out = pd.DataFrame(rows)
    out.to_csv(config.RESULTS_DIR / "blocked_cv_sensitivity.csv", index=False)

    # ------------------------------------------------ sanity check vs baseline
    base = pd.read_csv(config.RESULTS_DIR / "baseline_tuning_results.csv")
    base_cv = dict(zip(base["Family"], base["CV Mean (%)"]))
    print(config.SEP)
    print("  SANITY CHECK: random 5-fold phải tái lập CV Mean của baseline")
    print(config.SEP)
    fam_of = {"RBF tuned (C,gamma)": "RBF",
              "Polynomial (d,C,gamma)": "Polynomial",
              "Linear (C)": "Linear",
              "Quantum (C only)": "Quantum"}
    for r in rows:
        fam = fam_of[r["Model"]]
        diff = round(r["Random CV mean (%)"] - float(base_cv[fam]), 4)
        print(f"  {fam:11s} baseline {float(base_cv[fam]):6.2f}  "
              f"script {r['Random CV mean (%)']:6.2f}  lệch {diff:+.4f} pp")
        if abs(diff) > 1e-6:
            print("    CẢNH BÁO: protocol random không khớp baseline")

    print(config.SEP)
    total = time.perf_counter() - t_start
    print(f"  Runtime: {total:.1f} s")
    print("  Lưu ý: blocked CV chỉ là kiểm tra độ nhạy, KHÔNG thay thế grouped CV.")
    print(f"\nXong. Kết quả ghi vào {config.RESULTS_DIR}")


if __name__ == "__main__":
    main()
