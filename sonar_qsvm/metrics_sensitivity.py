"""Độ nhạy của kết luận holdout theo thước đo thứ cấp.

Vì sao cần module này. Bảng holdout của báo cáo chỉ xếp hạng theo accuracy. Với
63 mẫu và hai lớp lệch nhau (34 mine / 29 rock), accuracy có thể che mất việc
một mô hình chỉ đẩy ngưỡng quyết định. Module này giữ nguyên Protocol A — split
145/63 seed 42, preprocessing fit trên train — rồi báo thêm:

- balanced accuracy = (TPR + TNR) / 2,
- ROC-AUC từ ``decision_function`` (nhãn dương = mine, +1),
- bốn ô confusion,
- 1-nearest-neighbour (Euclidean, k=1) trên cùng không gian 6-PC.

RBF tuned được chọn bằng **flat CV trên đúng 145 mẫu train** (cùng lưới, cùng
tie-break như ``run_main``); holdout không tham gia bất kỳ bước chọn nào. Con số
63 mẫu chỉ để mô tả, không dùng để tuyên bố ý nghĩa thống kê: chênh lệch một
mẫu đã là 1.59 điểm.

Chạy:  python -m sonar_qsvm.metrics_sensitivity
Xuất:  results/metrics_sensitivity.csv
       results/knn_baseline.csv
"""

import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, balanced_accuracy_score,
                             confusion_matrix, roc_auc_score)
from sklearn.neighbors import KNeighborsClassifier

from . import config, data, evaluation, models
from .preprocessing import Preprocessor
from .quantum_kernel import gram, states


def _selected_rbf_config(X_train_raw, y_train, folds):
    """Chọn (C, gamma) của RBF bằng flat CV trên train.

    Hàm chỉ nhận dữ liệu train. Thứ tự sắp xếp sao chép đúng ``run_main``:
    CV mean giảm dần, rồi CV std tăng dần, rồi chuỗi tham số — cần thiết vì
    nhiều tổ hợp đồng hạng ở độ phân giải 29 mẫu/fold.
    """
    fold_data = evaluation.prepare_fold_data(X_train_raw, y_train, folds)
    rows = []
    for params in models.rbf_grid():
        spec = models.ModelSpec(str(params), "rbf", params)
        s = evaluation.cv_summary(spec, fold_data)
        rows.append({**params, "cv_mean": s["mean"], "cv_std": s["std"]})
    best = sorted(rows, key=lambda r: (-r["cv_mean"], r["cv_std"], str(r)))[0]
    svc_params = {k: v for k, v in best.items() if k not in ("cv_mean", "cv_std")}
    return svc_params, best


def _confusion(y_true, y_pred):
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[-1, 1]).ravel()
    return int(tn), int(fp), int(fn), int(tp)


def _score(y_true, y_pred, decision=None) -> dict:
    """Accuracy/balanced accuracy theo %, ROC-AUC theo xác suất xếp hạng."""
    tn, fp, fn, tp = _confusion(y_true, y_pred)
    n = len(y_true)
    out = {
        "accuracy_pct": float(accuracy_score(y_true, y_pred) * 100),
        "balanced_pct": float(balanced_accuracy_score(y_true, y_pred) * 100),
        "correct": int(tn + tp),
        "n": int(n),
        "true_rock": tn, "rock_as_mine": fp,
        "mine_as_rock": fn, "true_mine": tp,
        "auc": float("nan"),
    }
    if decision is not None:
        # y_true ∈ {-1, +1}; lớp dương của sklearn là +1 (mine), trùng dấu của
        # decision_function. Không đảo dấu.
        out["auc"] = float(roc_auc_score(y_true, decision))
    return out


def _rank(series) -> pd.Series:
    """Hạng 1 = cao nhất; đồng hạng dùng hạng nhỏ nhất."""
    return series.rank(ascending=False, method="min").astype(int)


def _knn_scores(Z_train, Z_test, y_train, y_test, label, features, note):
    clf = KNeighborsClassifier(n_neighbors=1, metric="euclidean")
    pred = clf.fit(Z_train, y_train).predict(Z_test)
    s = _score(y_test, pred)
    return {"Model": label, "Features": features,
            "Accuracy (%)": round(s["accuracy_pct"], 2),
            "Balanced Accuracy (%)": round(s["balanced_pct"], 2),
            "ROC-AUC": np.nan,
            "Correct (k/n)": f"{s['correct']}/{s['n']}",
            "True Rock": s["true_rock"], "Rock Predicted Mine": s["rock_as_mine"],
            "Mine Predicted Rock": s["mine_as_rock"], "True Mine": s["true_mine"],
            "Note": note}


def main():
    print(config.SEP)
    print("  ĐỘ NHẠY THEO THƯỚC ĐO THỨ CẤP — Protocol A, seed =", config.RANDOM_STATE)
    print(config.SEP)

    X, y = data.load_raw()
    split = data.make_split(X, y)
    prep = Preprocessor().fit(split.X_train_raw)
    X_tr = prep.transform(split.X_train_raw)       # 6-PC angle-scaled
    X_te = prep.transform(split.X_test_raw)
    y_tr, y_te = split.y_train, split.y_test

    # Kernel lượng tử của map chính, chỉ tính một lần.
    S_tr = states(X_tr)
    K_tr = gram(S_tr)
    K_te = gram(S_tr, states(X_te))

    # ------------------------------------------------------------------ 1. RBF tuned
    folds = evaluation.make_folds(y_tr)
    rbf_params, rbf_cv = _selected_rbf_config(split.X_train_raw, y_tr, folds)
    print(f"\n[1] RBF tuned chọn bằng flat CV trên train: {rbf_params} "
          f"(CV {rbf_cv['cv_mean']:.2f} ± {rbf_cv['cv_std']:.2f})")

    # ------------------------------------------------------------------ 2. models
    specs = [(sp, sp.params) for sp in models.primary_models()]
    specs.append((models.ModelSpec("RBF SVM (CV-tuned)", "rbf", rbf_params),
                  rbf_params))

    label_map = {
        "Quantum Kernel SVM": "QSVM (adjacent ZZ, C=1)",
        "Gaussian RBF SVM": "RBF (default: C=1, gamma=scale)",
        "Polynomial SVM (d=3)": "Polynomial (default: d=3, C=1, gamma=scale)",
        "Linear SVM": "Linear (default: C=1)",
        "RBF SVM (CV-tuned)": "RBF (CV-tuned)",
    }

    records = []
    for spec, params in specs:
        if spec.uses_kernel_matrix:
            clf = spec.build().fit(K_tr, y_tr)
            pred = clf.predict(K_te)
            dec = clf.decision_function(K_te)
        else:
            clf = spec.build().fit(X_tr, y_tr)
            pred = clf.predict(X_te)
            dec = clf.decision_function(X_te)
        s = _score(y_te, pred, dec)
        records.append({
            "Model": label_map[spec.name],
            "Config": str(params),
            "Accuracy (%)": s["accuracy_pct"],
            "Balanced Accuracy (%)": s["balanced_pct"],
            "ROC-AUC": s["auc"],
            "Correct (k/n)": f"{s['correct']}/{s['n']}",
            "Support Vectors": f"{len(clf.support_)}/{len(y_tr)}",
            "True Rock": s["true_rock"], "Rock Predicted Mine": s["rock_as_mine"],
            "Mine Predicted Rock": s["mine_as_rock"], "True Mine": s["true_mine"],
        })

    out = pd.DataFrame(records)
    # Hạng tính trên giá trị chưa làm tròn, rồi mới làm tròn để in.
    out["Rank by accuracy"] = _rank(out["Accuracy (%)"])
    out["Rank by balanced accuracy"] = _rank(out["Balanced Accuracy (%)"])
    out["Rank by ROC-AUC"] = _rank(out["ROC-AUC"])
    for col, nd in [("Accuracy (%)", 2), ("Balanced Accuracy (%)", 2),
                    ("ROC-AUC", 4)]:
        out[col] = out[col].round(nd)
    out = out[["Model", "Config", "Accuracy (%)", "Balanced Accuracy (%)",
               "ROC-AUC", "Correct (k/n)", "Support Vectors",
               "True Rock", "Rock Predicted Mine", "Mine Predicted Rock",
               "True Mine", "Rank by accuracy", "Rank by balanced accuracy",
               "Rank by ROC-AUC"]]

    print("\n[2] Holdout 63 mẫu:")
    for _, r in out.iterrows():
        print(f"    {r['Model']:42s} acc {r['Accuracy (%)']:6.2f}  "
              f"bal {r['Balanced Accuracy (%)']:6.2f}  AUC {r['ROC-AUC']:.4f}  "
              f"confusion [{r['True Rock']},{r['Rock Predicted Mine']},"
              f"{r['Mine Predicted Rock']},{r['True Mine']}]")
    out.to_csv(config.RESULTS_DIR / "metrics_sensitivity.csv", index=False)

    # ------------------------------------------------------------------ 3. ranking
    acc_order = out.sort_values("Rank by accuracy")["Model"].tolist()
    bal_order = out.sort_values("Rank by balanced accuracy")["Model"].tolist()
    auc_order = out.sort_values("Rank by ROC-AUC")["Model"].tolist()
    print("\n[3] Xếp hạng:")
    print("    accuracy        : " + " > ".join(acc_order))
    print("    balanced acc    : " + " > ".join(bal_order))
    print("    ROC-AUC         : " + " > ".join(auc_order))
    print(f"    Top-1 theo accuracy: {acc_order[0]}; "
          f"theo balanced: {bal_order[0]}; theo AUC: {auc_order[0]}")
    print("    LƯU Ý: 63 mẫu, một mẫu = 1.59 điểm; đây là mô tả, không phải "
          "kiểm định ý nghĩa. Không dùng holdout để chọn mô hình.")

    # ------------------------------------------------------------------ 4. 1-NN
    # Hai cách đọc "6-PC": (a) đúng vector đưa vào SVM cổ điển (đã MinMax
    # từng thành phần về [0, pi]), (b) toạ độ PCA trước bước MinMax. Euclidean
    # không bất biến với scale từng trục, nên báo cả hai để không che khác biệt.
    Z_pca_tr = prep.pca.transform(prep.scaler.transform(split.X_train_raw))
    Z_pca_te = prep.pca.transform(prep.scaler.transform(split.X_test_raw))

    knn_rows = [
        _knn_scores(X_tr, X_te, y_tr, y_te,
                    "1-NN (k=1, Euclidean)",
                    "6-PC angle-scaled (cùng input với SVM)",
                    "so sánh chính: cùng không gian 6 chiều với bảng trên"),
        _knn_scores(Z_pca_tr, Z_pca_te, y_tr, y_te,
                    "1-NN (k=1, Euclidean)",
                    "6-PC PCA scores (trước MinMax góc)",
                    "kiểm tra độ nhạy với scale từng trục; không dùng để chọn gì"),
    ]
    # Mốc tham chiếu: lớp đa số trong train, dự đoán hằng cho mọi mẫu test.
    majority = 1 if (y_tr == 1).sum() >= (y_tr == -1).sum() else -1
    pred_maj = np.full_like(y_te, majority)
    s_maj = _score(y_te, pred_maj)
    knn_rows.append({
        "Model": "Majority class (train prior)", "Features": "—",
        "Accuracy (%)": round(s_maj["accuracy_pct"], 2),
        "Balanced Accuracy (%)": round(s_maj["balanced_pct"], 2),
        "ROC-AUC": np.nan, "Correct (k/n)": f"{s_maj['correct']}/{s_maj['n']}",
        "True Rock": s_maj["true_rock"],
        "Rock Predicted Mine": s_maj["rock_as_mine"],
        "Mine Predicted Rock": s_maj["mine_as_rock"],
        "True Mine": s_maj["true_mine"],
        "Note": f"lớp đa số train = {'mine (+1)' if majority == 1 else 'rock (-1)'}; "
                "mốc tham chiếu, không phải kNN",
    })
    knn = pd.DataFrame(knn_rows)
    print("\n[4] 1-NN và mốc tham chiếu:")
    for _, r in knn.iterrows():
        print(f"    {r['Model']:32s} {r['Features']:44s} "
              f"acc {r['Accuracy (%)']:6.2f}  bal {r['Balanced Accuracy (%)']:6.2f}")
    knn.to_csv(config.RESULTS_DIR / "knn_baseline.csv", index=False)

    print(f"\nXong. Kết quả ghi vào {config.RESULTS_DIR}")


if __name__ == "__main__":
    main()
