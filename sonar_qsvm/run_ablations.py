"""Các thí nghiệm phụ: ablation mạch, bandwidth đối xứng, BTQK, robustness.

Chạy:  python -m sonar_qsvm.run_ablations
Xuất:  results/circuit_ablation_results.csv
       results/btqk_results.csv
       results/btqk_nested_results.csv
       results/robustness_results.csv
"""

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score

from . import config, data, evaluation, models
from .preprocessing import MinMaxScaler, Preprocessor, StandardScaler
from .quantum_kernel import (block_kernel, feature_map, feature_map_ent_only,
                             feature_map_ry_only, gram, states)


def _cv_kernel(circuit, X_train_raw, y_train, folds, C_grid=config.QUANTUM_C_GRID):
    """CV cho một feature map lượng tử, ở HAI cơ sở tuning song song.

    Trả về dict với hai cột, vì bảng ablation và bảng tuning của paper dùng hai
    cơ sở khác nhau, còn trước đây module này chỉ sinh ra một cơ sở:

    - ``fixed``: C = 1.0 cố định. Đây là cơ sở của bảng ablation trong paper —
      cùng một điểm C cho cả ba mạch, nên chênh lệch chỉ do feature map.
    - ``tuned``: chọn C tốt nhất trong từng fold trên C_GRID. Đây là cơ sở của
      các bảng tuning; không dùng để so ba mạch với nhau vì mỗi mạch có thể
      nhận một C khác nhau, khiến so sánh trộn cả hai hiệu ứng.

    Mỗi fold fit lại preprocessing riêng — đúng nguyên tắc leak-free.
    """
    inner = StratifiedKFold(config.INNER_SPLITS, shuffle=True,
                            random_state=config.INNER_SEED)
    fixed, tuned = [], []
    for tr, va in folds:
        prep = Preprocessor()
        prep.fit(X_train_raw[tr])
        A, B = prep.transform(X_train_raw[tr]), prep.transform(X_train_raw[va])
        S_A, S_B = states(A, circuit), states(B, circuit)
        KA, KB = gram(S_A), gram(S_A, S_B)

        def acc(c):
            return accuracy_score(
                y_train[va],
                SVC(kernel="precomputed", C=c).fit(KA, y_train[tr]).predict(KB)) * 100

        fixed.append(acc(1.0))

        # Cột "tuned" phải là ước lượng CV, không phải max trên chính fold đang
        # chấm. Chọn C bằng inner 5-fold trên fold-train rồi mới áp ra fold-val.
        yt = y_train[tr]
        best = (-1.0, C_grid[0])
        for c in C_grid:
            m = float(np.mean([
                accuracy_score(yt[iv], SVC(kernel="precomputed", C=c).fit(
                    KA[np.ix_(it, it)], yt[it]).predict(KA[np.ix_(iv, it)]))
                for it, iv in inner.split(KA, yt)]))
            if m > best[0]:
                best = (m, c)
        tuned.append(acc(best[1]))
    return {
        "fixed_mean": float(np.mean(fixed)), "fixed_std": float(np.std(fixed)),
        "tuned_mean": float(np.mean(tuned)), "tuned_std": float(np.std(tuned)),
        "fixed_folds": fixed, "tuned_folds": tuned,
    }


def ablation_circuits(split, folds):
    print("\n[A] Ablation mạch: RY-only / Entangling-only / Full")
    rows = []
    for label, circuit in [
        ("Single-qubit RY encoding", feature_map_ry_only),
        ("Entangling only (H + 10 CNOT)", feature_map_ent_only),
        ("Full (RY + 10 CNOT)", feature_map),
    ]:
        # holdout
        prep = Preprocessor().fit(split.X_train_raw)
        A = prep.transform(split.X_train_raw)
        B = prep.transform(split.X_test_raw)
        S_A, S_B = states(A, circuit), states(B, circuit)
        KA, KB = gram(S_A), gram(S_A, S_B)
        pred = SVC(kernel="precomputed", C=1.0).fit(KA, split.y_train).predict(KB)
        sc = evaluation.score_all(split.y_test, pred)
        # CV — hai cơ sở tuning, ghi cả hai để không cơ sở nào bị mất dấu
        cv = _cv_kernel(circuit, split.X_train_raw, split.y_train, folds)
        rows.append({"Configuration": label,
                     "Holdout Accuracy (%)": sc["accuracy"],
                     "Holdout Macro-F1 (%)": sc["macro_f1"],
                     "CV Mean Acc (%, C=1.0 fixed)": round(cv["fixed_mean"], 2),
                     "CV Std Acc (%, C=1.0 fixed)": round(cv["fixed_std"], 2),
                     "CV Mean Acc (%, C tuned)": round(cv["tuned_mean"], 2),
                     "CV Std Acc (%, C tuned)": round(cv["tuned_std"], 2)})
        print(f"    {label:32s} holdout {sc['accuracy']:6.2f}  "
              f"CV(C=1) {cv['fixed_mean']:6.2f} ± {cv['fixed_std']:4.2f}  "
              f"CV(tuned) {cv['tuned_mean']:6.2f} ± {cv['tuned_std']:4.2f}")
    pd.DataFrame(rows).to_csv(
        config.RESULTS_DIR / "circuit_ablation_results.csv", index=False)


def btqk(split):
    print("\n[C] BTQK 6 khối x 10 qubit trên 60 đặc trưng (holdout đơn lẻ)")
    s60 = StandardScaler().fit(split.X_train_raw)
    a60 = MinMaxScaler((0, np.pi)).fit(s60.transform(split.X_train_raw))
    A = a60.transform(s60.transform(split.X_train_raw))
    B = a60.transform(s60.transform(split.X_test_raw))
    K_tr, K_te = block_kernel(A, B)
    rows = []
    for c in [1.0, 2.0]:
        pred = SVC(kernel="precomputed", C=c).fit(K_tr, split.y_train).predict(K_te)
        sc = evaluation.score_all(split.y_test, pred)
        rows.append({"Model": f"BTQK (C={c})", "Accuracy (%)": sc["accuracy"],
                     "Macro-F1 (%)": sc["macro_f1"]})
        print(f"    BTQK C={c}: {sc['accuracy']:.2f}%")
    # 88.89% là holdout đơn lẻ trên 63 mẫu và không dùng để xếp hạng; nested CV
    # được tính riêng trong btqk_nested() và ghi ra btqk_nested_results.csv.
    print("    LƯU Ý: đây là holdout đơn lẻ (63 mẫu), không dùng để xếp hạng;")
    print("    nested CV ở btqk_nested() — xem btqk_nested_results.csv.")
    pd.DataFrame(rows).to_csv(config.RESULTS_DIR / "btqk_results.csv", index=False)


def btqk_nested(split):
    """Nested CV cho BTQK: chọn C bằng inner 5-fold, chấm bằng outer 5-fold.

    Con số 88.89% mà paper trích là holdout của MỘT split 63 mẫu; nó không cho
    biết BTQK tổng quát hoá ra sao. Hàm này trả lời câu đó, và là điều kiện để
    dùng BTQK như bằng chứng cho "nút thắt là kiến trúc encoding".

    Ghi chú: mỗi outer fold gọi block_kernel đúng một lần với (A, [A;B]), nhưng
    block_kernel mô phỏng X_train_q và X_test_q riêng rẽ, mà X_test_q chứa A, nên
    A thực tế được mô phỏng hai lần. Không ảnh hưởng kết quả, chỉ ảnh hưởng thời
    gian chạy.
    """
    from sklearn.model_selection import StratifiedKFold
    from sklearn.metrics import accuracy_score as acc

    outer = StratifiedKFold(config.N_SPLITS, shuffle=True,
                            random_state=config.RANDOM_STATE)
    inner = StratifiedKFold(config.INNER_SPLITS, shuffle=True,
                            random_state=config.INNER_SEED)
    scores, picks = [], []
    for tr, va in outer.split(split.X_train_raw, split.y_train):
        s60 = StandardScaler().fit(split.X_train_raw[tr])
        a60 = MinMaxScaler((0, np.pi)).fit(s60.transform(split.X_train_raw[tr]))
        A = a60.transform(s60.transform(split.X_train_raw[tr]))
        B = a60.transform(s60.transform(split.X_train_raw[va]))
        Kall = block_kernel(A, np.vstack([A, B]))[1]     # (len(A)+len(B), len(A))
        K, K_va = Kall[:len(A)], Kall[len(A):]
        yt = split.y_train[tr]
        best = (-1.0, 1.0)
        for c in [1.0, 2.0]:
            m = float(np.mean([
                acc(yt[iv], SVC(kernel="precomputed", C=c).fit(
                    K[np.ix_(it, it)], yt[it]).predict(K[np.ix_(iv, it)]))
                for it, iv in inner.split(K, yt)]))
            if m > best[0]:
                best = (m, c)
        picks.append(best[1])
        scores.append(acc(split.y_train[va], SVC(
            kernel="precomputed", C=best[1]).fit(K, yt).predict(K_va)) * 100)
    return (float(np.mean(scores)), float(np.std(scores)), scores, picks)


def label_noise_robustness(split, n_reps=30):
    """Nhiễu nhãn: QSVM vs RBF tuned vs RBF cùng bandwidth (surrogate).

    Hai điều cần đúng ở đây, vì chúng từng sai:
    - ``n_reps = 30`` khớp với con số ghi trong caption của paper ("30 common
      draws per row"); trước đây code dùng 20.
    - Khoảng tin cậy của hiệu Q − surrogate phải được TÍNH và LƯU, không chỉ
      xuất hiện trong prose. CI là bootstrap paired trên chính 30 lần rút nhãn,
      nên nó đo độ bất định do việc chọn mẫu nhãn bị lật.
    """
    print("\n[D] Chịu nhiễu nhãn: so với RBF tuned VÀ RBF cùng bandwidth (surrogate)")

    prep = Preprocessor().fit(split.X_train_raw)
    A = prep.transform(split.X_train_raw)
    B = prep.transform(split.X_test_raw)
    S_A = states(A)
    K = gram(S_A)
    K_B = gram(S_A, states(B))
    gamma_surrogate, cka_val = models.bandwidth_matched_rbf(K, A)
    # HAI generator riêng: chuỗi lật nhãn và chuỗi bootstrap không được dùng
    # chung một RNG. Nếu dùng chung, việc thêm/bớt một phép bootstrap sẽ làm
    # lệch toàn bộ các mức nhiễu phía sau — bảng số đổi chỉ vì một chẩn đoán
    # phụ, không phải vì dữ liệu.
    rng_boot = np.random.default_rng(1)
    rows = []
    for frac in [0.0, 0.05, 0.10, 0.20, 0.30]:
        qs, rt, rs, r10 = [], [], [], []
        for rep in range(n_reps):
            yn = split.y_train.copy()
            if frac > 0:
                # Seed theo (mức nhiễu, lần lặp) chứ không dùng một chuỗi chung:
                # thêm/bớt một mức nhiễu sẽ không làm lệch số rút của các mức
                # khác. Đây là bài học từ lần thêm mức 5% làm đổi toàn bộ bảng.
                rng_lvl = np.random.default_rng(
                    1000 * int(round(frac * 100)) + rep)
                idx = rng_lvl.choice(len(yn), int(frac * len(yn)), replace=False)
                yn[idx] *= -1
            qs.append(accuracy_score(
                split.y_test,
                SVC(kernel="precomputed", C=1.0).fit(K, yn).predict(K_B)) * 100)
            rt.append(accuracy_score(
                split.y_test,
                SVC(kernel="rbf", C=10, gamma=2.0).fit(A, yn).predict(B)) * 100)
            rs.append(accuracy_score(
                split.y_test,
                SVC(kernel="rbf", C=1, gamma=gamma_surrogate).fit(A, yn).predict(B)) * 100)
            # Surrogate thứ hai: CÙNG C=10 với RBF tuned, chỉ giữ gamma ở γ*.
            # Nhờ vậy so sánh "quantum vs surrogate" tách được ảnh hưởng của
            # bandwidth khỏi ảnh hưởng của regularization — chỗ reviewer sẽ hỏi.
            r10.append(accuracy_score(
                split.y_test,
                SVC(kernel="rbf", C=10, gamma=gamma_surrogate).fit(A, yn).predict(B)) * 100)
        qs, rt, rs, r10 = (np.array(qs), np.array(rt), np.array(rs),
                           np.array(r10))
        d = qs - rs                       # paired trên cùng lần rút nhãn
        dt = qs - rt
        d10 = qs - r10
        # Mỗi đại lượng có generator riêng, seed theo (mức nhiễu, đại lượng):
        # thêm/bớt một mức hay một CI không làm lệch endpoint của các CI khác.
        lvl = int(round(frac * 100))
        rng_b = np.random.default_rng(10_000 + lvl)
        boot = np.array([d[rng_b.integers(0, n_reps, n_reps)].mean()
                         for _ in range(config.N_BOOTSTRAP)])
        rng_bt = np.random.default_rng(20_000 + lvl)
        boot_t = np.array([dt[rng_bt.integers(0, n_reps, n_reps)].mean()
                           for _ in range(config.N_BOOTSTRAP)])
        rng_b10 = np.random.default_rng(30_000 + lvl)
        boot10 = np.array([d10[rng_b10.integers(0, n_reps, n_reps)].mean()
                           for _ in range(config.N_BOOTSTRAP)])
        rows.append({"Flip rate": frac,
                     "Draws": n_reps,
                     "QSVM (%)": round(float(qs.mean()), 2),
                     "RBF tuned (%)": round(float(rt.mean()), 2),
                     "RBF surrogate (%)": round(float(rs.mean()), 2),
                     "Q - tuned (pp)": round(float(dt.mean()), 2),
                     "Q - tuned 95% CI": (
                         f"[{np.percentile(boot_t, 2.5):+.2f}, "
                         f"{np.percentile(boot_t, 97.5):+.2f}]"),
                     "Q - surrogate (pp)": round(float(d.mean()), 2),
                     "Q - surrogate 95% CI": (
                         f"[{np.percentile(boot, 2.5):+.2f}, "
                         f"{np.percentile(boot, 97.5):+.2f}]"),
                     "RBF surrogate C=10 (%)": round(float(r10.mean()), 2),
                     "Q - surrogate C=10 (pp)": round(float(d10.mean()), 2),
                     "Q - surrogate C=10 95% CI": (
                         f"[{np.percentile(boot10, 2.5):+.2f}, "
                         f"{np.percentile(boot10, 97.5):+.2f}]")})
        print(f"    flip {frac*100:4.0f}%  QSVM {qs.mean():6.2f}  "
              f"RBF tuned {rt.mean():6.2f}  surrogate {rs.mean():6.2f}  "
              f"Q−tuned {dt.mean():+6.2f} "
              f"[{np.percentile(boot_t, 2.5):+.2f}, {np.percentile(boot_t, 97.5):+.2f}]  "
              f"Q−surr {d.mean():+6.2f} "
              f"[{np.percentile(boot, 2.5):+.2f}, {np.percentile(boot, 97.5):+.2f}]  "
              f"(γ*={gamma_surrogate:.2f}, CKA={cka_val:.3f})")
    pd.DataFrame(rows).to_csv(
        config.RESULTS_DIR / "robustness_results.csv", index=False)


def main():
    print(config.SEP)
    print("  CÁC THÍ NGHIỆM PHỤ")
    print(config.SEP)
    X, y = data.load_raw()
    split = data.make_split(X, y)
    folds = evaluation.make_folds(split.y_train)

    ablation_circuits(split, folds)
    btqk(split)
    m, sd, folds_n, picks = btqk_nested(split)
    print(f"\n[C2] BTQK nested CV: {m:.2f} ± {sd:.2f}  folds {[round(v,2) for v in folds_n]}")
    pd.DataFrame([{"Model": "BTQK (C selected inside each fold)",
                   "Nested CV Mean (%)": round(m, 2),
                   "Nested CV Std (%)": round(sd, 2),
                   "Folds": str([round(v, 2) for v in folds_n]),
                   "Selected": " | ".join(f"C={c}" for c in picks)}]).to_csv(
        config.RESULTS_DIR / "btqk_nested_results.csv", index=False)
    label_noise_robustness(split)
    print(f"\nXong. Kết quả ghi vào {config.RESULTS_DIR}")


if __name__ == "__main__":
    main()
