"""Các biến thể feature map — tái lập Table "Quantum Feature-Map Variants".

Vì sao cần module này. Paper có một bảng so sánh bốn biến thể kiến trúc:
adjacent ZZ (đề xuất), ring ZZ 2 vòng, full ZZ 15 cặp, và amplitude encoding.
Các hàng đó trước đây không có implementation nào trong package — chúng chỉ
tồn tại trong log thăm dò. Module này dựng lại đủ bốn biến thể lượng tử và đo chúng
bằng **nested CV**, tức chọn (α, C) hoặc C bên trong từng outer fold.

Điểm phương pháp quan trọng. Bản thăm dò cũ lấy max trên C *tại chính fold
đang chấm điểm*, nên con số là "đường bao trên" chứ không phải ước lượng CV.
Ở đây mỗi outer fold tự chọn tham số bằng inner 5-fold trên phần outer-train,
đúng như mọi bảng khác của đồ án. Vì vậy con số nested ở đây thấp hơn bản cũ
và là con số nên trích.

Chạy:  python -m sonar_qsvm.feature_maps
Xuất:  results/feature_map_variants_results.csv
       results/feature_map_pairwise_results.csv
"""

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score
from sklearn.model_selection import StratifiedKFold
from sklearn.svm import SVC

from . import config, data, evaluation
from .preprocessing import Preprocessor, gamma_scale_of
from .quantum_kernel import (amplitude_kernel, feature_map, feature_map_full_zz,
                             feature_map_ring2, gram, states)

# Biến thể lượng tử: (tên, hàm mạch, có tune alpha?, có tune C?)
QVARIANTS = [
    ("Adjacent ZZ, 1 rep (proposed)", feature_map, True, True),
    ("Ring ZZ, 2 reps", feature_map_ring2, False, True),
    ("Full ZZ (15 pairs)", feature_map_full_zz, True, True),
]


def _prep(alpha):
    return Preprocessor(alpha=alpha)


def _cv_matrix(circuit, X_raw, y, folds, alphas):
    """Ma trận accuracy trung bình theo (alpha, C), mỗi fold fit lại prep."""
    out = {}
    for a in alphas:
        for c in config.QUANTUM_C_GRID:
            accs = []
            for tr, va in folds:
                p = _prep(a).fit(X_raw[tr])
                A, B = p.transform(X_raw[tr]), p.transform(X_raw[va])
                S_A, S_B = states(A, circuit), states(B, circuit)
                accs.append(accuracy_score(
                    y[va], SVC(kernel="precomputed", C=c).fit(
                        gram(S_A), y[tr]).predict(gram(S_A, S_B))))
            out[(round(a, 4), c)] = float(np.mean(accs)) * 100
    return out


def _oneparam_rbf(split, folds, gamma):
    """RBF với gamma CỐ ĐỊNH, chỉ tune C — đối chứng cùng số tham số với ring.

    Mục đích là tách "chất lượng kernel" khỏi "nhiễu của thủ tục chọn": nested CV
    phạt họ tìm 2 tham số nặng hơn họ tìm 1 tham số, nên so sánh ring với RBF
    tuned trộn lẫn hai hiệu ứng. Ở đây RBF chỉ tìm C, đúng như ring.
    """
    Xr, yr = split.X_train_raw, split.y_train

    def fit_score(C, tr, va):
        p = _prep(1.0).fit(Xr[tr])
        A, B = p.transform(Xr[tr]), p.transform(Xr[va])
        return accuracy_score(yr[va], SVC(kernel="rbf", C=C, gamma=gamma).fit(
            A, yr[tr]).predict(B)) * 100

    flat_scores = {C: float(np.mean([fit_score(C, tr, va) for tr, va in folds]))
                   for C in config.RBF_C_GRID}
    best_c, flat = max(flat_scores.items(), key=lambda kv: kv[1])

    outer = StratifiedKFold(config.N_SPLITS, shuffle=True,
                            random_state=config.RANDOM_STATE)
    inner = StratifiedKFold(config.INNER_SPLITS, shuffle=True,
                            random_state=config.INNER_SEED)
    folds_n, picks = [], []
    for tr, va in outer.split(Xr, yr):
        p = _prep(1.0).fit(Xr[tr])
        A = p.transform(Xr[tr])
        yt = yr[tr]
        inner_map = {}
        for C in config.RBF_C_GRID:
            inner_map[C] = float(np.mean([
                accuracy_score(yt[iv], SVC(kernel="rbf", C=C, gamma=gamma).fit(
                    A[it], yt[it]).predict(A[iv]))
                for it, iv in inner.split(A, yt)]))
        top = max(inner_map.values())
        pick = [C for C, v in inner_map.items() if abs(v - top) < 1e-12][0]
        picks.append(pick)
        folds_n.append(fit_score(pick, tr, va))

    p = _prep(1.0).fit(Xr)
    A, B = p.transform(Xr), p.transform(split.X_test_raw)
    ho = evaluation.score_all(split.y_test, SVC(
        kernel="rbf", C=best_c, gamma=gamma).fit(A, yr).predict(B))["accuracy"]
    return {"flat": flat, "best_c": best_c, "nest": float(np.mean(folds_n)),
            "nest_sd": float(np.std(folds_n)), "folds": folds_n,
            "picks": picks, "ho": ho}


def _nested(circuit, X_raw, y, alphas):
    """Nested: outer 5-fold chấm điểm, inner 5-fold chọn (alpha, C)."""
    outer = StratifiedKFold(config.N_SPLITS, shuffle=True,
                            random_state=config.RANDOM_STATE)
    inner = StratifiedKFold(config.INNER_SPLITS, shuffle=True,
                            random_state=config.INNER_SEED)
    scores, picks = [], []
    for tr, va in outer.split(X_raw, y):
        yt, yv = y[tr], y[va]
        best = (-1.0, None)
        for a in alphas:
            p = _prep(a).fit(X_raw[tr])
            A = p.transform(X_raw[tr])
            K = gram(states(A, circuit))
            for c in config.QUANTUM_C_GRID:
                accs = [accuracy_score(
                    yt[iv], SVC(kernel="precomputed", C=c).fit(
                        K[np.ix_(it, it)], yt[it]).predict(K[np.ix_(iv, it)]))
                    for it, iv in inner.split(K, yt)]
                m = float(np.mean(accs))
                if m > best[0]:
                    best = (m, (a, c))
        a, c = best[1]
        p = _prep(a).fit(X_raw[tr])
        A, B = p.transform(X_raw[tr]), p.transform(X_raw[va])
        S_A, S_B = states(A, circuit), states(B, circuit)
        scores.append(accuracy_score(
            yv, SVC(kernel="precomputed", C=c).fit(
                gram(S_A), yt).predict(gram(S_A, S_B))) * 100)
        picks.append(f"alpha={a:g}pi, C={c}")
    return float(np.mean(scores)), float(np.std(scores)), scores, picks


def main():
    print(config.SEP)
    print("  BIẾN THỂ FEATURE MAP (nested CV + flat CV)")
    print(config.SEP)

    X, y = data.load_raw()
    split = data.make_split(X, y)
    folds = evaluation.make_folds(split.y_train)
    Xr, yr = split.X_train_raw, split.y_train
    rows = []

    for name, circuit, tune_alpha, tune_c in QVARIANTS:
        alphas = config.ALPHA_MULTIPLIERS if tune_alpha else [1.0]
        grid = _cv_matrix(circuit, Xr, yr, folds, alphas)
        (a_star, c_star), flat = max(grid.items(), key=lambda kv: kv[1])
        nest, nsd, nfolds, picks = _nested(circuit, Xr, yr, alphas)

        # holdout tại cấu hình flat-grid chọn (chỉ để tham khảo)
        p = _prep(a_star).fit(Xr)
        A, B = p.transform(Xr), p.transform(split.X_test_raw)
        S_A, S_B = states(A, circuit), states(B, circuit)
        ho = evaluation.score_all(split.y_test, SVC(
            kernel="precomputed", C=c_star).fit(
                gram(S_A), yr).predict(gram(S_A, S_B)))["accuracy"]

        rows.append({
            "Variant": name,
            "Tuned parameters": "(alpha, C)" if tune_alpha else "C",
            "Flat CV (%)": round(flat, 2),
            "Selected (flat)": f"alpha={a_star:g}pi, C={c_star}",
            "Nested CV (%)": round(nest, 2),
            "Nested SD (%)": round(nsd, 2),
            "Nested folds": str([round(v, 2) for v in nfolds]),
            "Nested picks": " | ".join(picks),
            "Holdout (%)": ho,
        })
        print(f"    {name:32s} flat {flat:6.2f} (α={a_star:g}π, C={c_star})  "
              f"nested {nest:6.2f} ± {nsd:4.2f}  holdout {ho:6.2f}")

    # ------------------------------------------------ RBF một tham số
    # Đối chứng công bằng về SỐ THAM SỐ. Ring ZZ chỉ tune C; RBF tune (C, gamma).
    # Nested CV phạt RBF nặng hơn vì không gian tìm kiếm lớn hơn, nên so sánh
    # ring với "RBF tuned" trộn chất lượng kernel với nhiễu của thủ tục chọn.
    # Khối này giữ gamma CỐ ĐỊNH ở bốn giá trị có ý nghĩa — gamma_scale của
    # sklearn, gamma* khớp quantum (1.30), và gamma tuned (2.0) — rồi chỉ tune C.
    print("\n    RBF một tham số (gamma cố định, chỉ tune C):")
    for label, gam in [("scale", gamma_scale_of(_prep(1.0).fit(Xr).transform(Xr))),
                       ("1.30 (full-map match)", 1.30),
                       ("4.00 (ring match)", 4.0),
                       ("2.00 (tuned)", 2.0)]:
        res = _oneparam_rbf(split, folds, gam)
        rows.append({
            "Variant": f"RBF (C only), gamma={label}",
            "Tuned parameters": "C",
            "Flat CV (%)": round(res["flat"], 2),
            "Selected (flat)": f"C={res['best_c']}, gamma={gam:.3f}",
            "Nested CV (%)": round(res["nest"], 2),
            "Nested SD (%)": round(res["nest_sd"], 2),
            "Nested folds": str([round(v, 2) for v in res["folds"]]),
            "Nested picks": " | ".join(f"C={c}" for c in res["picks"]),
            "Holdout (%)": res["ho"],
        })
        print(f"      gamma={label:16s} flat {res['flat']:6.2f} (C={res['best_c']})  "
              f"nested {res['nest']:6.2f} ± {res['nest_sd']:4.2f}  holdout {res['ho']:6.2f}")

    # ------------------------------------------------ amplitude encoding
    # Nạp 60 đặc trưng vào 64 biên độ: kernel = cos^2, một kernel cổ điển.
    print("\n    Amplitude encoding (60 -> 64 biên độ):")
    for label, kw in [("Amplitude (raw)", {}),
                      ("Amplitude (mean-centred)", {"centre": True}),
                      ("Amplitude (clipped >= 0)", {"clip": True})]:
        accs, best_c, ho_best = {}, None, None
        for c in config.QUANTUM_C_GRID:
            fold_acc = []
            for tr, va in folds:
                A, B = Xr[tr], Xr[va]
                fold_acc.append(accuracy_score(
                    yr[va], SVC(kernel="precomputed", C=c).fit(
                        amplitude_kernel(A, A, **kw), yr[tr]).predict(
                            amplitude_kernel(A, B, **kw))))
            accs[c] = float(np.mean(fold_acc)) * 100
        best_c, flat = max(accs.items(), key=lambda kv: kv[1])
        ho_best = evaluation.score_all(
            split.y_test, SVC(kernel="precomputed", C=best_c).fit(
                amplitude_kernel(Xr, Xr, **kw), yr).predict(
                    amplitude_kernel(Xr, split.X_test_raw, **kw)))["accuracy"]
        rows.append({
            "Variant": label,
            "Tuned parameters": "C",
            "Flat CV (%)": round(flat, 2),
            "Selected (flat)": f"C={best_c}",
            # NaN chứ không phải "—": cột số phải giữ dtype số, nếu không mọi
            # consumer (report, audit) phải parse chuỗi.
            "Nested CV (%)": np.nan, "Nested SD (%)": np.nan,
            "Nested folds": "", "Nested picks": "",
            "Holdout (%)": ho_best,
        })
        print(f"      {label:26s} flat {flat:6.2f} (C={best_c})  holdout {ho_best:6.2f}")

    pd.DataFrame(rows).to_csv(
        config.RESULTS_DIR / "feature_map_variants_results.csv", index=False)

    # ------------------------------------------------ so sánh cặp trên nested
    # Một biến thể chỉ hơn kém có ý nghĩa nếu khác biệt vượt được độ tản mát
    # giữa các fold. So sánh với Polynomial/RBF lấy từ nested_cv_results.csv do
    # run_main sinh ra (cùng fold ngoài, cùng seed).
    import ast
    pair_rows = []
    try:
        nc = pd.read_csv(config.RESULTS_DIR / "nested_cv_results.csv")
        ref = {r["Model"]: ast.literal_eval(r["Folds"]) for _, r in nc.iterrows()}
        qn = {r["Variant"]: ast.literal_eval(r["Nested folds"])
              for r in rows if r["Nested folds"]}
        for a, b in [("Ring ZZ, 2 reps", "Polynomial"),
                     ("Ring ZZ, 2 reps", "RBF"),
                     ("Ring ZZ, 2 reps", "RBF (C only), gamma=4.00 (ring match)"),
                     ("Ring ZZ, 2 reps", "RBF (C only), gamma=1.30 (full-map match)"),
                     ("Ring ZZ, 2 reps", "RBF (C only), gamma=2.00 (tuned)"),
                     ("Adjacent ZZ, 1 rep (proposed)", "RBF (C only), gamma=1.30 (full-map match)"),
                     ("Adjacent ZZ, 1 rep (proposed)", "Polynomial"),
                     ("Full ZZ (15 pairs)", "Polynomial"),
                     ("Ring ZZ, 2 reps", "Adjacent ZZ, 1 rep (proposed)"),
                     ("Ring ZZ, 2 reps", "Full ZZ (15 pairs)")]:
            fa, fb = qn.get(a) or ref.get(a), qn.get(b) or ref.get(b)
            if not fa or not fb:
                continue
            n_tr, n_te = len(folds[0][0]), len(folds[0][1])
            t = evaluation.paired_t(fa, fb, n_train=n_tr, n_test=n_te)
            pair_rows.append({"A": a, "B": b,
                              "A mean (%)": round(float(np.mean(fa)), 2),
                              "B mean (%)": round(float(np.mean(fb)), 2),
                              "Diff (pp)": t["mean_diff_pp"],
                              "t": t["t_raw"], "p": t["p_raw"],
                              "Nadeau-Bengio p": t.get("p_nadeau_bengio", "")})
            print(f"    {a[:24]:24s} vs {b[:24]:24s} {t['mean_diff_pp']:+6.2f} pp "
                  f"p={t['p_raw']}  NB p={t.get('p_nadeau_bengio','')}")
        pd.DataFrame(pair_rows).to_csv(
            config.RESULTS_DIR / "feature_map_pairwise_results.csv", index=False)
    except FileNotFoundError:
        print("    (thiếu nested_cv_results.csv — bỏ qua so sánh cặp)")

    print(f"\nXong. Kết quả ghi vào {config.RESULTS_DIR}")


if __name__ == "__main__":
    main()
