"""Thí nghiệm chính: so sánh bốn họ kernel và xuất các bảng kết quả.

Chạy:  python -m sonar_qsvm.run_main
Xuất:  results/benchmark_holdout_results.csv
       results/benchmark_cv_results.csv
       results/baseline_tuning_results.csv
       results/nested_cv_results.csv
       results/significance_tests_results.csv
       results/summary_metrics.json
"""

import json

import numpy as np
import pandas as pd

from . import config, data, evaluation, models
from .preprocessing import Preprocessor, out_of_range_report
from .quantum_kernel import gram, kernel_diagnostics, states


def main():
    print(config.SEP)
    print("  THÍ NGHIỆM CHÍNH — Protocol A, seed =", config.RANDOM_STATE)
    print(config.SEP)

    # ---------------------------------------------------------- 1. dữ liệu
    X, y = data.load_raw()
    split = data.make_split(X, y)
    desc = data.describe(X, y)
    split_info = split.summary()
    print(f"\n[1] Dữ liệu: {desc['n_samples']} mẫu, {desc['n_features']} đặc trưng, "
          f"{desc['n_mine']} mine / {desc['n_rock']} rock")
    print(f"    Chia: {split_info['n_train']} train / {split_info['n_test']} test "
          f"(stratified, seed {config.RANDOM_STATE})")

    prep = Preprocessor()
    X_tr_q = prep.fit_transform(split.X_train_raw)
    X_te_q = prep.transform(split.X_test_raw)
    print(f"    PCA giữ {prep.explained_variance_pct:.2f}% phương sai")
    oob = out_of_range_report(X_te_q)
    print(f"    Giá trị test vượt [0, pi]: {oob}")

    # Cấu trúc thứ tự file: đây là nguồn của con số Spearman rho được trích trong
    # paper (mục về giới hạn của split). Không có bước này thì con số đó không có
    # artifact nào sinh ra nó.
    order = data.order_structure(X, y)
    pd.DataFrame([{"Quantity": k, "Value": v} for k, v in order.items()]).to_csv(
        config.RESULTS_DIR / "order_structure_results.csv", index=False)
    print(f"    Thứ tự file: {order['label_transitions']} lần đổi nhãn; "
          f"Spearman(mine) {order['mine_spearman']:.4f} (p={order['mine_pvalue']:.1e}), "
          f"Spearman(rock) {order['rock_spearman']:.4f}")

    # ---------------------------------------------------------- 2. kernel
    print("\n[2] Tính state vector và ma trận kernel...")
    S_tr = states(X_tr_q)
    S_te = states(X_te_q)
    K_tr, K_te = gram(S_tr), gram(S_tr, S_te)
    diag = kernel_diagnostics(K_tr, split.y_train)
    print(f"    Gram train {K_tr.shape}, rank {diag['rank']}, "
          f"effective rank {diag['effective_rank']}, cond {diag['condition_number']:.1e}")
    print(f"    Off-diagonal trung bình {diag['offdiag_mean']}, "
          f"{diag['frac_offdiag_below_0.01']*100:.1f}% < 0.01")

    # ---------------------------------------------------------- 3. holdout
    print("\n[3] Đánh giá trên tập holdout (63 mẫu, tham số mặc định)...")
    specs = models.primary_models() + [
        models.ModelSpec("Quantum Kernel SVM (C=2.0)", "precomputed", {"C": 2.0},
                         uses_kernel_matrix=True)]
    holdout_rows, preds = [], {}
    for spec in specs:
        if spec.uses_kernel_matrix:
            pred, clf = models.fit_predict_kernel(spec, K_tr, split.y_train, K_te)
        else:
            pred, clf = models.fit_predict(spec, X_tr_q, split.y_train, X_te_q)
        preds[spec.name] = pred
        sc = evaluation.score_all(split.y_test, pred)
        ci = evaluation.wilson_interval(int((pred == split.y_test).sum()),
                                        len(split.y_test))
        holdout_rows.append({
            "Model": spec.name,
            "Accuracy (%)": sc["accuracy"],
            "Macro-F1 (%)": sc["macro_f1"],
            "Macro-Precision (%)": sc["macro_precision"],
            "Macro-Recall (%)": sc["macro_recall"],
            "Correct (k/n)": f"{int((pred == split.y_test).sum())}/{len(split.y_test)}",
            "Wilson 95% CI": f"{ci[0]}–{ci[1]}",
            "Support Vectors": f"{len(clf.support_)}/{len(split.y_train)}",
            # Thành phần confusion matrix: make_figures cần bốn cột này để vẽ
            # panel lỗi. Trước đây chúng không được ghi nên panel đó trống.
            "True Rock": sc["true_rock"],
            "Rock Predicted Mine": sc["rock_as_mine"],
            "Mine Predicted Rock": sc["mine_as_rock"],
            "True Mine": sc["true_mine"],
        })
        print(f"    {spec.name:34s} acc {sc['accuracy']:6.2f}  "
              f"F1 {sc['macro_f1']:6.2f}  CI {ci[0]}–{ci[1]}")
    pd.DataFrame(holdout_rows).to_csv(
        config.RESULTS_DIR / "benchmark_holdout_results.csv", index=False)

    # ---------------------------------------------------------- 4. CV
    print("\n[4] Cross-validation 5-fold trên tập huấn luyện...")
    folds = evaluation.make_folds(split.y_train)
    fold_data = evaluation.prepare_fold_data(split.X_train_raw, split.y_train, folds)
    cv_rows, cv_folds = [], {}
    for spec in specs:
        s = evaluation.cv_summary(spec, fold_data)
        cv_folds[spec.name] = s["folds"]
        cv_rows.append({"Model": spec.name,
                        "Mean CV Accuracy (%)": s["mean"],
                        "Std CV Accuracy (%)": s["std"],
                        "Fold Accuracies": str(s["folds"])})
        print(f"    {spec.name:34s} {s['mean']:6.2f} ± {s['std']:4.2f}  {s['folds']}")
    pd.DataFrame(cv_rows).to_csv(
        config.RESULTS_DIR / "benchmark_cv_results.csv", index=False)

    # ---------------------------------------------------------- 5. tuning
    print("\n[5] Equal-budget tuning (mỗi họ kernel có lưới riêng)...")

    def cv_for_grid(kernel, grid):
        rows = []
        for params in grid:
            spec = models.ModelSpec(str(params), kernel, params,
                                    uses_kernel_matrix=(kernel == "precomputed"))
            row = evaluation.cv_summary(spec, fold_data)
            rows.append({**params, "cv_mean": row["mean"], "cv_std": row["std"]})
        # Tie-break tường minh: CV cao hơn, rồi CV std thấp hơn, rồi tên tham số.
        # Cần thiết vì nhiều tổ hợp đồng hạng ở độ phân giải của 5 fold 29 mẫu.
        return sorted(rows, key=lambda r: (-r["cv_mean"], r["cv_std"], str(r)))

    tuning = {}
    for family, kernel, grid in [
        ("RBF", "rbf", models.rbf_grid()),
        ("Polynomial", "poly", models.poly_grid()),
        ("Linear", "linear", models.linear_grid()),
    ]:
        ranked = cv_for_grid(kernel, grid)
        tuning[family] = ranked
        print(f"    {family:11s} tốt nhất: {ranked[0]}")

    # quantum: chỉ C trước, rồi C × alpha ở run_ablations
    q_ranked = []
    for c in config.QUANTUM_C_GRID:
        spec = models.ModelSpec(f"C={c}", "precomputed", {"C": c},
                                uses_kernel_matrix=True)
        row = evaluation.cv_summary(spec, fold_data)
        q_ranked.append({"C": c, "cv_mean": row["mean"], "cv_std": row["std"]})
    tuning["Quantum"] = sorted(q_ranked, key=lambda r: (-r["cv_mean"], r["cv_std"], str(r)))
    print(f"    Quantum     tốt nhất: {tuning['Quantum'][0]}")

    # Xuất TOÀN BỘ lưới, không chỉ hàng tốt nhất. Table III của paper (khảo sát
    # C) và hai hàng phương sai trong Table VI trước đây chỉ tồn tại trong bộ
    # nhớ của hàm này, nên không có artifact nào sinh ra chúng.
    grid_rows = []
    for family, ranked in tuning.items():
        for rank, row in enumerate(ranked, 1):
            grid_rows.append({"Family": family, "Rank": rank,
                              **{k: (str(v) if isinstance(v, dict) else v)
                                 for k, v in row.items()}})
    pd.DataFrame(grid_rows).to_csv(
        config.RESULTS_DIR / "tuning_grid_results.csv", index=False)

    c_survey = [{"C": r["C"], "CV Mean (%)": r["cv_mean"],
                 "CV Std (%)": r["cv_std"]} for r in tuning["Quantum"]]
    pd.DataFrame(c_survey).to_csv(
        config.RESULTS_DIR / "c_grid_survey_results.csv", index=False)

    # holdout của cấu hình tốt nhất mỗi họ
    def svc_params(row):
        """Bỏ các khoá thống kê, chỉ giữ tham số thật của SVC."""
        return {k: v for k, v in row.items() if k not in ("cv_mean", "cv_std")}

    print("\n[5b] Holdout của cấu hình được chọn bằng CV...")
    selected = {}
    best_rbf = tuning["RBF"][0]
    spec = models.ModelSpec("RBF tuned", "rbf", svc_params(best_rbf))
    pred, _ = models.fit_predict(spec, X_tr_q, split.y_train, X_te_q)
    selected["RBF"] = {"config": str(svc_params(best_rbf)), "cv_mean": best_rbf["cv_mean"],
                       **evaluation.score_all(split.y_test, pred)}

    best_poly = tuning["Polynomial"][0]
    spec = models.ModelSpec("Poly tuned", "poly", svc_params(best_poly))
    pred, _ = models.fit_predict(spec, X_tr_q, split.y_train, X_te_q)
    selected["Polynomial"] = {"config": str(svc_params(best_poly)),
                              "cv_mean": best_poly["cv_mean"],
                              **evaluation.score_all(split.y_test, pred)}

    best_lin = tuning["Linear"][0]
    spec = models.ModelSpec("Linear tuned", "linear", svc_params(best_lin))
    pred, _ = models.fit_predict(spec, X_tr_q, split.y_train, X_te_q)
    selected["Linear"] = {"config": str(svc_params(best_lin)), "cv_mean": best_lin["cv_mean"],
                          **evaluation.score_all(split.y_test, pred)}

    best_q = tuning["Quantum"][0]
    spec = models.ModelSpec("QSVM tuned", "precomputed", {"C": best_q["C"]},
                            uses_kernel_matrix=True)
    pred, _ = models.fit_predict_kernel(spec, K_tr, split.y_train, K_te)
    selected["Quantum"] = {"config": f"{{'C': {best_q['C']}}}",
                           "cv_mean": best_q["cv_mean"],
                           **evaluation.score_all(split.y_test, pred)}
    for fam, v in selected.items():
        print(f"    {fam:11s} {v['config']:42s} CV {v['cv_mean']:6.2f} "
              f"holdout {v['accuracy']:6.2f}")
    pd.DataFrame([
        {"Family": k, "Config": v["config"], "CV Mean (%)": v["cv_mean"],
         "Holdout Acc (%)": v["accuracy"], "Holdout F1 (%)": v["macro_f1"]}
        for k, v in selected.items()
    ]).to_csv(config.RESULTS_DIR / "baseline_tuning_results.csv", index=False)

    # ---------------------------------------------------------- 6. nested CV
    print("\n[6] Nested cross-validation...")
    nested = {}
    # grid cho mỗi họ: tham số SVC KHÔNG gồm 'kernel' — kernel được quyết định
    # bởi cờ is_kernel để tránh trùng tham số.
    family_grids = [
        ("RBF", models.rbf_grid(), False, "rbf"),
        ("Polynomial", models.poly_grid(), False, "poly"),
        ("Linear", models.linear_grid(), False, "linear"),
        ("Quantum", models.quantum_grid(), True, "precomputed"),
    ]
    for family, grid, is_k, kern in family_grids:
        res = evaluation.nested_cv(split.X_train_raw, split.y_train, grid, is_k,
                                   kernel=kern)
        nested[family] = res
        print(f"    {family:11s} {res['mean']:6.2f} ± {res['std']:4.2f}  "
              f"folds {res['folds']}", flush=True)
    pd.DataFrame([
        {"Model": k, "Nested CV Mean (%)": v["mean"],
         "Nested CV Std (%)": v["std"], "Folds": str(v["folds"]),
         "Selected": " | ".join(v["picks"])}
        for k, v in nested.items()
    ]).to_csv(config.RESULTS_DIR / "nested_cv_results.csv", index=False)

    # ---------------------------------------------------------- 7. kiểm định
    print("\n[7] Kiểm định ý nghĩa...")
    pairs = [("Quantum Kernel SVM", "Gaussian RBF SVM"),
             ("Quantum Kernel SVM", "Polynomial SVM (d=3)"),
             ("Quantum Kernel SVM", "Linear SVM")]
    sig_rows = []
    for a, b in pairs:
        mc = evaluation.mcnemar_exact(preds[a], preds[b], split.y_test)
        bs = evaluation.bootstrap_diff(preds[a], preds[b], split.y_test)
        sig_rows.append({"Comparison": f"{a} vs {b}", "Test": "McNemar (holdout)",
                         "Statistic": f"{mc['only_a_correct']} vs {mc['only_b_correct']}",
                         "p-value": mc["p_value"],
                         "Observed difference (pp)": bs["observed_pp"],
                         "Difference 95% CI (bootstrap)": str(bs["ci95"]),
                         "Nadeau-Bengio t": "", "Nadeau-Bengio p": "",
                         "Fold basis": "holdout (63 mẫu)", "Note": ""})
        print(f"    {a} vs {b}: McNemar p={mc['p_value']}, "
              f"bootstrap {bs['observed_pp']:+.2f} pp CI {bs['ci95']}")

    # Biến thể C=2.0 được paper báo cáo RIÊNG, nên kiểm định của nó cũng phải có
    # trong artifact — nếu không thì các p-value đó chỉ tồn tại trong prose.
    for b in ["Gaussian RBF SVM", "Polynomial SVM (d=3)", "Linear SVM"]:
        mc = evaluation.mcnemar_exact(
            preds["Quantum Kernel SVM (C=2.0)"], preds[b], split.y_test)
        sig_rows.append({
            "Comparison": f"Quantum Kernel SVM (C=2.0) vs {b}",
            "Test": "McNemar (holdout)",
            "Statistic": f"{mc['only_a_correct']} vs {mc['only_b_correct']}",
            "p-value": mc["p_value"],
            "Observed difference (pp)": "", "Difference 95% CI (bootstrap)": "",
            "Nadeau-Bengio t": "", "Nadeau-Bengio p": "",
            "Fold basis": "holdout (63 mẫu)", "Note": "biến thể khảo sát C=2.0"})
        print(f"    QSVM(C=2.0) vs {b}: McNemar p={mc['p_value']} "
              f"({mc['only_a_correct']} vs {mc['only_b_correct']})")

    # --- kiểm định trên các fold. Có HAI cơ sở, và chúng trả lời hai câu khác nhau:
    #     "nested" = mỗi fold tự chọn hyperparameter bên trong (không thiên lệch
    #                do selection) — cơ sở đúng để so sánh năng lực tổng quát hoá.
    #     "flat"   = cấu hình cố định/đã tune trên toàn bộ train — cơ sở của
    #                bảng so sánh cấu hình mặc định (benchmark_cv_results.csv).
    #     Ghi cả hai vào CSV để mọi con số trong paper đều truy được về artifact.
    n_fold_train = len(split.y_train) * 4 // 5
    n_fold_test = len(split.y_train) // 5

    def _fold_test(label, folds_a, folds_b, basis, note=""):
        res = evaluation.paired_t(folds_a, folds_b,
                                  n_train=n_fold_train, n_test=n_fold_test)
        row = {"Comparison": label,
               "Test": f"Paired t ({basis} folds)",
               "Statistic": f"t={res['t_raw']}",
               "p-value": res["p_raw"],
               "Observed difference (pp)": res["mean_diff_pp"],
               "Difference 95% CI (bootstrap)": "",
               "Nadeau-Bengio t": res.get("t_nadeau_bengio", ""),
               "Nadeau-Bengio p": res.get("p_nadeau_bengio", ""),
               "Fold basis": basis,
               "Note": note}
        print(f"    {label:26s} [{basis:6s}] t={res['t_raw']:+.3f} "
              f"p={res['p_raw']:.4f}  NB t={res.get('t_nadeau_bengio', float('nan')):+.3f} "
              f"p={res.get('p_nadeau_bengio', float('nan')):.4f}")
        return row

    _fix = "cả bốn mô hình ở cấu hình mặc định C=1.0 (benchmark_cv_results.csv)"
    _nest = "hyperparameter chọn trong từng outer fold"
    sig_rows.append(_fold_test("Quantum Kernel SVM vs Gaussian RBF SVM",
                               nested["Quantum"]["folds"], nested["RBF"]["folds"],
                               "nested", _nest))
    sig_rows.append(_fold_test("Quantum Kernel SVM vs Polynomial SVM (d=3)",
                               nested["Quantum"]["folds"], nested["Polynomial"]["folds"],
                               "nested", _nest))
    sig_rows.append(_fold_test("Quantum Kernel SVM vs Linear SVM",
                               nested["Quantum"]["folds"], nested["Linear"]["folds"],
                               "nested", _nest))
    sig_rows.append(_fold_test("Polynomial vs RBF",
                               nested["Polynomial"]["folds"], nested["RBF"]["folds"],
                               "nested", _nest))
    sig_rows.append(_fold_test("Quantum Kernel SVM vs Gaussian RBF SVM",
                               cv_folds["Quantum Kernel SVM"], cv_folds["Gaussian RBF SVM"],
                               "flat", _fix))
    sig_rows.append(_fold_test("Quantum Kernel SVM vs Polynomial SVM (d=3)",
                               cv_folds["Quantum Kernel SVM"], cv_folds["Polynomial SVM (d=3)"],
                               "flat", _fix))
    sig_rows.append(_fold_test("Quantum Kernel SVM vs Linear SVM",
                               cv_folds["Quantum Kernel SVM"], cv_folds["Linear SVM"],
                               "flat", _fix))
    sig_rows.append(_fold_test("Polynomial vs RBF",
                               cv_folds["Polynomial SVM (d=3)"], cv_folds["Gaussian RBF SVM"],
                               "flat", "cấu hình đã tune, không nested"))
    # Holm trên ĐÚNG sáu phép kiểm định được trích trong Table VI. Hiệu chỉnh
    # đa so sánh chỉ có nghĩa trong một họ xác định, nên họ được khai báo tường
    # minh thay vì áp lên cả 14 hàng (gồm cả các biến thể không so sánh với nhau).
    holm_keys = [
        ("Quantum Kernel SVM vs Gaussian RBF SVM", "McNemar (holdout)"),
        ("Quantum Kernel SVM vs Polynomial SVM (d=3)", "McNemar (holdout)"),
        ("Quantum Kernel SVM vs Linear SVM", "McNemar (holdout)"),
        ("Quantum Kernel SVM vs Gaussian RBF SVM", "Paired t (flat folds)"),
        ("Quantum Kernel SVM vs Polynomial SVM (d=3)", "Paired t (flat folds)"),
        ("Polynomial vs RBF", "Paired t (nested folds)"),
    ]
    idx = [i for i, r in enumerate(sig_rows)
           if (r["Comparison"], r["Test"]) in holm_keys]
    assert len(idx) == len(holm_keys) == 6, f"Holm family phải đúng 6 test, got {len(idx)}"
    # Với paired t, dùng p Nadeau–Bengio; McNemar không có NB nên dùng p thô.
    def effective_p(i):
        p = sig_rows[i].get("Nadeau-Bengio p")
        if p is None or (isinstance(p, float) and np.isnan(p)):
            return sig_rows[i]["p-value"]
        return p

    ordered = sorted(idx, key=effective_p)
    m = len(ordered)
    running = 0.0
    for rank, i in enumerate(ordered):
        adj = min(1.0, (m - rank) * effective_p(i))
        running = max(running, adj)          # Holm là step-down, phải đơn điệu
        sig_rows[i]["p (Holm, 6 tests)"] = round(running, 4)
    for i, r in enumerate(sig_rows):
        r.setdefault("p (Holm, 6 tests)", "")
    print("    Holm (6 tests): " + ", ".join(
        f"{sig_rows[i]['Comparison'][:24]} p={sig_rows[i]['p (Holm, 6 tests)']}"
        for i in ordered))
    pd.DataFrame(sig_rows).to_csv(
        config.RESULTS_DIR / "significance_tests_results.csv", index=False)

    # ---------------------------------------------------------- 8. lưu JSON
    summary = {
        "protocol": "Protocol A: preprocessing fit trên train, CV chỉ trên 145 mẫu",
        "dataset": desc,
        "split": split_info,
        "pca_variance_kept_percent": round(prep.explained_variance_pct, 2),
        # 2/378 giá trị test rơi ra ngoài [0, pi] sau khi áp biến đổi của train.
        # Paper trích con số này, nên nó phải nằm trong artifact.
        "angle_out_of_range": oob,
        "order_structure": order,
        "kernel_diagnostics": diag,
        "holdout_results": holdout_rows,
        "cv_results": cv_rows,
        "cv_selected_holdout": selected,
        "nested_cv": nested,
        "significance": sig_rows,
    }
    with open(config.RESULTS_DIR / "summary_metrics.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print(f"\nXong. Kết quả ghi vào {config.RESULTS_DIR}")


if __name__ == "__main__":
    main()
