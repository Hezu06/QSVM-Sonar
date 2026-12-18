"""Kiểm tra độ nhạy: refit toàn bộ preprocessing bên trong từng inner fold.

Vì sao cần module này. ``nested_repeats.py`` (và ``evaluation.nested_cv``) fit
StandardScaler -> PCA(6) -> MinMax một lần trên outer-train rồi dùng lại cho cả
5 inner fold. Khi đó inner-validation — vốn là một phần của outer-train — đã góp
mặt vào scaler/PCA dùng để chọn hyperparameter. Đây là một dạng selection leak:
điểm outer-validation vẫn sạch (preprocessing của outer fold chỉ fit trên
outer-train, không thấy outer-validation), nhưng thủ tục chọn hyperparameter có
thể lạc quan và chọn cấu hình khác với khi inner fold được đối xử độc lập.

Protocol đúng ở đây: mỗi inner split fit lại TOÀN BỘ pipeline trên inner-train,
transform inner-train/inner-validation, chọn hyperparameter trên inner-validation;
sau đó fit lại pipeline trên outer-train, huấn luyện cấu hình đã chọn và chấm
điểm outer-validation. Không có thông tin nào của outer-validation đi vào bất kỳ
bước fit hay chọn nào. Với kernel lượng tử, state vector được tính lại từ
inner-train đã transform của chính inner split đó, không tái dùng state của
outer-train.

Cùng 10 partition (seed 42..51), cùng outer 5-fold stratified, cùng inner 5-fold
seed 7 như ``nested_repeats.py``, nên chênh lệch so với bảng cũ chỉ do thay đổi
duy nhất: phạm vi fit của preprocessing.

Bốn model bắt buộc (Quantum C-only, RBF tuned, Polynomial, Linear) luôn chạy.
Quantum (alpha,C) là tuỳ chọn, bật bằng ``--with-alpha``: nó cần một bộ state
vector riêng cho mỗi alpha trên mỗi inner split, đo được ~36 giây/seed khi máy
rảnh (>170 giây/seed khi có tải đồng thời), tức lâu hơn cả bốn model kia cộng
lại. Vì vậy mặc định tắt, và kết quả được ghi tăng dần sau từng model.

Chạy:  python -m sonar_qsvm.inner_refit_sensitivity [--with-alpha]
Xuất:  results/inner_refit_sensitivity.csv   (mean/SD/min/max qua 10 seed)
       results/inner_refit_comparison.csv    (refit vs nested hiện có)
       results/inner_refit_sensitivity_long.csv  (per-seed + picks)
"""

import argparse
import time

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score
from sklearn.model_selection import StratifiedKFold
from sklearn.svm import SVC

from . import config, data
from .models import linear_grid, poly_grid, rbf_grid
from .preprocessing import Preprocessor
from .quantum_kernel import feature_map, gram, states

SEEDS = list(range(config.RANDOM_STATE, config.RANDOM_STATE + 10))


def _inner_folds(y):
    """5 inner fold stratified, seed 7 — giống hệt nested_repeats."""
    inner = StratifiedKFold(config.INNER_SPLITS, shuffle=True,
                            random_state=config.INNER_SEED)
    return list(inner.split(np.zeros(len(y)), y))


# ------------------------------------------------------------ chọn hyperparameter
def _select_sklearn(X_raw, y, grid, kernel):
    """Chọn trên inner-validation; mỗi inner split fit lại preprocessing.

    Điểm của một tổ hợp là accuracy trung bình trên 5 inner fold. Hoà điểm lấy
    tổ hợp đứng trước trong grid (``np.argmax`` trả vị trí max đầu tiên), đúng
    quy ước của ``evaluation._select_cached`` (chỉ cập nhật khi ``>``).
    """
    scores = np.zeros(len(grid))
    folds = _inner_folds(y)
    for itr, iva in folds:
        prep = Preprocessor().fit(X_raw[itr])
        A = prep.transform(X_raw[itr])
        B = prep.transform(X_raw[iva])
        for j, params in enumerate(grid):
            pred = SVC(kernel=kernel, **params).fit(A, y[itr]).predict(B)
            scores[j] += accuracy_score(y[iva], pred)
    best = grid[int(np.argmax(scores))]
    return best


def _select_quantum(X_raw, y, c_grid, circuit=feature_map):
    """Như ``_select_sklearn`` nhưng kernel precomputed từ mạch.

    State vector của inner-train được tính MỘT LẦN cho mỗi inner split rồi tái
    dùng cho mọi C — cùng dữ liệu, cùng mạch, nên không đổi kết quả; đây chỉ là
    cache trong phạm vi một inner split, không bắc cầu sang outer-train.
    """
    scores = np.zeros(len(c_grid))
    folds = _inner_folds(y)
    for itr, iva in folds:
        prep = Preprocessor().fit(X_raw[itr])
        A = prep.transform(X_raw[itr])
        B = prep.transform(X_raw[iva])
        S_A = states(A, circuit)
        K_tr = gram(S_A)
        K_va = gram(S_A, states(B, circuit))
        for j, c in enumerate(c_grid):
            pred = SVC(kernel="precomputed", C=c).fit(K_tr, y[itr]).predict(K_va)
            scores[j] += accuracy_score(y[iva], pred)
    return float(c_grid[int(np.argmax(scores))])


def _select_quantum_alpha(X_raw, y, alphas, c_grid, circuit=feature_map):
    """Chọn (alpha, C) với preprocessing refit trên từng inner-train.

    Alpha là biên trên của MinMax (alpha*pi), nên mỗi alpha cần một
    Preprocessor/state vector riêng; trong mỗi alpha, state được tính một lần
    và tái dùng cho mọi C.
    """
    combos = [(a, c) for a in alphas for c in c_grid]
    scores = np.zeros(len(combos))
    folds = _inner_folds(y)
    for itr, iva in folds:
        for ai, a in enumerate(alphas):
            prep = Preprocessor(alpha=a).fit(X_raw[itr])
            A = prep.transform(X_raw[itr])
            B = prep.transform(X_raw[iva])
            S_A = states(A, circuit)
            K_tr = gram(S_A)
            K_va = gram(S_A, states(B, circuit))
            for ci, c in enumerate(c_grid):
                j = ai * len(c_grid) + ci
                pred = SVC(kernel="precomputed", C=c).fit(K_tr, y[itr]).predict(K_va)
                scores[j] += accuracy_score(y[iva], pred)
    return combos[int(np.argmax(scores))]


# ------------------------------------------------------------ chấm outer fold
def _score_sklearn(X_raw, y, tr, va, params, kernel):
    """Fit preprocessing trên TOÀN BỘ outer-train rồi chấm outer-validation."""
    prep = Preprocessor().fit(X_raw[tr])
    A = prep.transform(X_raw[tr])
    B = prep.transform(X_raw[va])
    pred = SVC(kernel=kernel, **params).fit(A, y[tr]).predict(B)
    return accuracy_score(y[va], pred) * 100


def _score_quantum(X_raw, y, tr, va, c, circuit=feature_map, alpha=1.0):
    prep = Preprocessor(alpha=alpha).fit(X_raw[tr])
    A = prep.transform(X_raw[tr])
    B = prep.transform(X_raw[va])
    S_A = states(A, circuit)
    pred = SVC(kernel="precomputed", C=c).fit(
        gram(S_A), y[tr]).predict(gram(S_A, states(B, circuit)))
    return accuracy_score(y[va], pred) * 100


# ------------------------------------------------------------ một partition
def _run_partition(X_raw, y, select, score, seed):
    """Outer 5-fold: chọn bên trong bằng ``select``, chấm bằng ``score``."""
    outer = StratifiedKFold(config.N_SPLITS, shuffle=True, random_state=seed)
    folds, picks = [], []
    for tr, va in outer.split(X_raw, y):
        best = select(X_raw[tr], y[tr])
        folds.append(score(X_raw, y, tr, va, best))
        picks.append(best)
    return folds, picks


def _models(with_alpha=False):
    """(tên, select, score) — tên khớp nested_repeats_results.csv.

    Bốn model bắt buộc đứng trước; Quantum (alpha,C) chỉ thêm khi
    ``with_alpha``. Kết quả được ghi tăng dần sau từng model, nên nếu model
    tuỳ chọn phải dừng thì bốn model bắt buộc vẫn nằm trong CSV.
    """
    models = [
        ("Quantum (C only)",
         lambda X_in, y_in: _select_quantum(
             X_in, y_in, config.QUANTUM_C_GRID),
         lambda X_raw, y, tr, va, c: _score_quantum(
             X_raw, y, tr, va, c)),
        ("RBF tuned (C,gamma)",
         lambda X_in, y_in: _select_sklearn(
             X_in, y_in, rbf_grid(), "rbf"),
         lambda X_raw, y, tr, va, p: _score_sklearn(
             X_raw, y, tr, va, p, "rbf")),
        ("Polynomial (d,C,gamma)",
         lambda X_in, y_in: _select_sklearn(
             X_in, y_in, poly_grid(), "poly"),
         lambda X_raw, y, tr, va, p: _score_sklearn(
             X_raw, y, tr, va, p, "poly")),
        ("Linear (C)",
         lambda X_in, y_in: _select_sklearn(
             X_in, y_in, linear_grid(), "linear"),
         lambda X_raw, y, tr, va, p: _score_sklearn(
             X_raw, y, tr, va, p, "linear")),
    ]
    if with_alpha:
        # Tuỳ chọn, chạy sau cùng: 6 alpha x 6 C, mỗi alpha cần một bộ state
        # vector riêng cho mỗi inner split.
        models.append(
            ("Quantum (alpha,C)",
             lambda X_in, y_in: _select_quantum_alpha(
                 X_in, y_in, config.ALPHA_MULTIPLIERS, config.QUANTUM_C_GRID),
             lambda X_raw, y, tr, va, best: _score_quantum(
                 X_raw, y, tr, va, best[1], alpha=best[0])))
    return models


def _comparison_rows(rows):
    """So sánh các hàng đã tính với nested_repeats_results.csv."""
    ref_path = config.RESULTS_DIR / "nested_repeats_results.csv"
    ref = pd.read_csv(ref_path)
    ref_mean = dict(zip(ref["Model"], ref["Mean across seeds (%)"]))
    ref_sd = dict(zip(ref["Model"], ref["SD across seeds (%)"]))
    missing = [r["Model"] for r in rows if r["Model"] not in ref_mean]
    if missing:
        raise RuntimeError(f"Thiếu model trong {ref_path.name}: {missing}")
    comp = [{
        "Model": r["Model"],
        "Existing nested mean (%)": float(ref_mean[r["Model"]]),
        "Refit-inner mean (%)": r["Mean across seeds (%)"],
        "Delta (pp)": round(r["Mean across seeds (%)"]
                            - float(ref_mean[r["Model"]]), 2),
    } for r in rows]
    return comp, ref_sd


def main():
    parser = argparse.ArgumentParser(
        description="Nested CV với preprocessing refit trong từng inner fold.")
    parser.add_argument(
        "--with-alpha", action="store_true",
        help="thêm Quantum (alpha,C); chậm hơn ~4-5 lần bốn model bắt buộc")
    args = parser.parse_args()

    t_start = time.perf_counter()
    print(config.SEP)
    print("  INNER-REFIT SENSITIVITY — preprocessing fit lại trong từng inner fold")
    print(config.SEP)

    X, y = data.load_raw()
    split = data.make_split(X, y)
    Xr, yr = split.X_train_raw, split.y_train
    print(f"  {len(yr)} mẫu train ({int((yr == 1).sum())} M / "
          f"{int((yr == -1).sum())} R); outer {config.N_SPLITS}-fold, "
          f"inner {config.INNER_SPLITS}-fold (seed {config.INNER_SEED})")
    print(f"  seeds = {SEEDS}")
    print(f"  models: bốn bắt buộc"
          f"{' + Quantum (alpha,C)' if args.with_alpha else ''}")
    print("  Mọi con số dưới đây: accuracy trung bình 5 outer fold, "
          "preprocessing fit lại trên từng inner-train.\n")

    models = _models(args.with_alpha)
    rows, long_rows = [], []
    timings = {}
    for name, select, score in models:
        t_model = time.perf_counter()
        per_seed = []
        for seed in SEEDS:
            folds, picks = _run_partition(Xr, yr, select, score, seed)
            m = float(np.mean(folds))
            per_seed.append(m)
            long_rows.append({
                "Model": name, "Seed": seed,
                "Nested CV Mean (%)": round(m, 2),
                "Nested CV SD within seed (%)": round(float(np.std(folds)), 2),
                "Picks": str(picks),
            })
            print(f"  {name:26s} seed={seed}  {m:6.2f}  "
                  f"folds={[round(f, 2) for f in folds]}", flush=True)
        rows.append({
            "Model": name,
            "Mean across seeds (%)": round(float(np.mean(per_seed)), 2),
            "SD across seeds (%)": round(float(np.std(per_seed)), 2),
            "Min (%)": round(float(np.min(per_seed)), 2),
            "Max (%)": round(float(np.max(per_seed)), 2),
            "Per-seed means": str([round(v, 2) for v in per_seed]),
        })
        timings[name] = time.perf_counter() - t_model
        # Ghi tăng dần: bốn model bắt buộc đứng trước, nên nếu model tuỳ chọn
        # phải dừng giữa chừng thì artifact vẫn đủ cho bốn model bắt buộc.
        pd.DataFrame(rows).to_csv(
            config.RESULTS_DIR / "inner_refit_sensitivity.csv", index=False)
        pd.DataFrame(long_rows).to_csv(
            config.RESULTS_DIR / "inner_refit_sensitivity_long.csv", index=False)
        pd.DataFrame(_comparison_rows(rows)[0]).to_csv(
            config.RESULTS_DIR / "inner_refit_comparison.csv", index=False)
        print(f"  => {name:26s} {rows[-1]['Mean across seeds (%)']:6.2f} "
              f"± {rows[-1]['SD across seeds (%)']:4.2f}  "
              f"[{rows[-1]['Min (%)']:.2f}, {rows[-1]['Max (%)']:.2f}]  "
              f"({timings[name]:.1f}s)\n", flush=True)

    # ------------------------------------------------ so với nested hiện có
    comp_rows, ref_sd = _comparison_rows(rows)
    print(config.SEP)
    print("  SO SÁNH: refit-inner (đúng protocol) vs nested hiện có")
    print(config.SEP)
    print(f"  Nguồn bảng cũ: nested_repeats_results.csv")
    for r, c in zip(rows, comp_rows):
        print(f"  {c['Model']:26s} cũ {c['Existing nested mean (%)']:6.2f} "
              f"± {float(ref_sd[c['Model']]):4.2f}  ->  refit "
              f"{c['Refit-inner mean (%)']:6.2f} ± {r['SD across seeds (%)']:4.2f}"
              f"   delta {c['Delta (pp)']:+6.2f} pp")

    total = time.perf_counter() - t_start
    print(config.SEP)
    print("  RUNTIME")
    print(config.SEP)
    for name, sec in timings.items():
        print(f"  {name:26s} {sec:8.1f} s")
    print(f"  {'TOTAL':26s} {total:8.1f} s")
    print(f"\nXong. Kết quả ghi vào {config.RESULTS_DIR}")


if __name__ == "__main__":
    main()
