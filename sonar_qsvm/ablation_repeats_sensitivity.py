"""Ablation mạch lặp trên 10 partition: thứ hạng một partition có bền không?

Báo cáo hiện đọc bảng ablation từ **một** partition (seed 42, 5 fold). Với 29
mẫu mỗi fold, một fold lệch 1–2 mẫu đã đổi vài điểm, nên câu hỏi cần trả lời
là: thứ hạng RY-only / entangling-only / full map có giữ nguyên khi lặp lại
toàn bộ nested CV trên 10 partition khác nhau không?

Protocol giống hệt ``nested_repeats.py`` và ``evaluation.nested_cv``:
outer 5-fold (seed 42..51) chỉ chấm điểm, inner 5-fold (seed 7) chọn **C only**
trên lưới ``config.QUANTUM_C_GRID``; mỗi outer fold fit lại
StandardScaler/PCA/MinMax trên outer-train. Holdout 63 mẫu không được dùng.
Kernel của các inner fold là submatrix của Gram outer-train (cùng một kernel
theo từng mẫu), nên chỉ cần mô phỏng state vector một lần cho mỗi outer fold.

Chạy:  python -m sonar_qsvm.ablation_repeats_sensitivity
Xuất:  results/ablation_repeats_sensitivity.csv
"""

import time

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score
from sklearn.model_selection import StratifiedKFold
from sklearn.svm import SVC

from . import config, data
from .preprocessing import Preprocessor
from .quantum_kernel import (feature_map, feature_map_ent_only,
                             feature_map_ry_only, gram, states)

SEEDS = list(range(config.RANDOM_STATE, config.RANDOM_STATE + 10))

CONFIGS = [
    ("Single-qubit RY encoding", feature_map_ry_only),
    ("Entangling only (H + 10 CNOT)", feature_map_ent_only),
    ("Full (RY + 10 CNOT)", feature_map),
]


def _nested_circuit(circuit, X_raw, y, outer_seed):
    """Nested CV C-only cho một feature map; trả về điểm 5 outer fold.

    Chọn C đúng thứ tự lưới và tie-break "giữ kết quả đầu tiên khi bằng nhau"
    như ``evaluation._select_cached`` — nếu không, các partition có thể chọn C
    khác nhau chỉ vì thứ tự duyệt.
    """
    outer = StratifiedKFold(config.N_SPLITS, shuffle=True,
                            random_state=outer_seed)
    inner = StratifiedKFold(config.INNER_SPLITS, shuffle=True,
                            random_state=config.INNER_SEED)
    scores = []
    for tr, va in outer.split(X_raw, y):
        prep = Preprocessor().fit(X_raw[tr])
        A = prep.transform(X_raw[tr])
        B = prep.transform(X_raw[va])
        yt, yv = y[tr], y[va]

        S_A = states(A, circuit)
        K = gram(S_A)
        K_va = gram(S_A, states(B, circuit))

        best_score, best_c = -1.0, config.QUANTUM_C_GRID[0]
        for c in config.QUANTUM_C_GRID:
            accs = []
            for it, iv in inner.split(K, yt):
                pred = SVC(kernel="precomputed", C=c).fit(
                    K[np.ix_(it, it)], yt[it]).predict(K[np.ix_(iv, it)])
                accs.append(accuracy_score(yt[iv], pred))
            m = float(np.mean(accs))
            if m > best_score:
                best_score, best_c = m, c

        pred = SVC(kernel="precomputed", C=best_c).fit(K, yt).predict(K_va)
        scores.append(accuracy_score(yv, pred) * 100)
    return scores


def _rank_high(values, ascending=False):
    """Hạng 1 = cao nhất; đồng hạng dùng hạng nhỏ nhất (như pandas)."""
    s = pd.Series(values)
    return s.rank(ascending=ascending, method="min").astype(int).tolist()


def main():
    t0 = time.perf_counter()
    print(config.SEP)
    print("  ABLATION MẠCH — 10 PARTITION CỦA 145 MẪU TRAIN")
    print(config.SEP)

    X, y = data.load_raw()
    split = data.make_split(X, y)
    Xr, yr = split.X_train_raw, split.y_train
    print(f"    {len(yr)} mẫu train; seeds = {SEEDS}; "
          f"inner {config.INNER_SPLITS}-fold seed {config.INNER_SEED}; "
          f"C grid = {config.QUANTUM_C_GRID}")

    per_seed = {name: [] for name, _ in CONFIGS}
    for name, circuit in CONFIGS:
        for seed in SEEDS:
            folds = _nested_circuit(circuit, Xr, yr, seed)
            m = float(np.mean(folds))
            per_seed[name].append(m)
            print(f"    {name:32s} seed={seed}  {m:6.2f}  "
                  f"folds {[round(v, 2) for v in folds]}", flush=True)

    # Thứ hạng trong từng partition, để đếm thứ hạng có bền không.
    first_counts = {name: 0 for name, _ in CONFIGS}
    last_counts = {name: 0 for name, _ in CONFIGS}
    for i in range(len(SEEDS)):
        vals = [per_seed[name][i] for name, _ in CONFIGS]
        ranks = _rank_high(vals)
        for (name, _), r in zip(CONFIGS, ranks):
            if r == 1:
                first_counts[name] += 1
            if r == max(ranks):
                last_counts[name] += 1

    # Mốc một partition của báo cáo, chỉ để so — không dùng để tính gì.
    repo_one = {}
    abl_path = config.RESULTS_READ_DIR / "circuit_ablation_results.csv"
    if abl_path.exists():
        abl = pd.read_csv(abl_path)
        for _, r in abl.iterrows():
            repo_one[r["Configuration"]] = float(r["CV Mean Acc (%, C tuned)"])

    full_vals = np.array(per_seed["Full (RY + 10 CNOT)"])
    rows = []
    for name, _ in CONFIGS:
        vals = np.array(per_seed[name])
        diff = vals - full_vals
        row = {
            "Configuration": name,
            "Mean across seeds (%)": round(float(vals.mean()), 2),
            "SD across seeds (%)": round(float(vals.std()), 2),
            "Min (%)": round(float(vals.min()), 2),
            "Max (%)": round(float(vals.max()), 2),
            "N partitions": len(SEEDS),
            "Per-seed means": str([float(round(v, 2)) for v in vals]),
            "Seeds": f"{SEEDS[0]}..{SEEDS[-1]}",
            "Protocol": "nested CV, outer 5-fold chấm điểm, inner 5-fold chọn C only",
            "Mean diff vs Full (pp)": round(float(diff.mean()), 2),
            "SD diff vs Full (pp)": round(float(diff.std()), 2),
            "Seeds ahead of Full (of 10)": int(np.sum(diff > 0)),
            "Times ranked first (of 10)": int(first_counts[name]),
            "Times ranked last (of 10)": int(last_counts[name]),
            "Repo one-partition CV tuned (%, seed 42)": repo_one.get(name, np.nan),
        }
        row["Delta at seed 42 vs repo (pp)"] = (
            round(float(vals[0] - repo_one[name]), 2) if name in repo_one else np.nan)
        rows.append(row)

    out = pd.DataFrame(rows)
    out["Rank by mean"] = _rank_high(out["Mean across seeds (%)"].tolist())
    out = out[["Configuration", "Mean across seeds (%)", "SD across seeds (%)",
               "Min (%)", "Max (%)", "N partitions", "Rank by mean",
               "Per-seed means", "Seeds", "Protocol",
               "Mean diff vs Full (pp)", "SD diff vs Full (pp)",
               "Seeds ahead of Full (of 10)", "Times ranked first (of 10)",
               "Times ranked last (of 10)",
               "Repo one-partition CV tuned (%, seed 42)",
               "Delta at seed 42 vs repo (pp)"]]
    out.to_csv(config.RESULTS_DIR / "ablation_repeats_sensitivity.csv", index=False)

    print("\n[1] Tổng hợp 10 partition:")
    for _, r in out.iterrows():
        print(f"    {r['Configuration']:32s} {r['Mean across seeds (%)']:6.2f} "
              f"± {r['SD across seeds (%)']:4.2f}  "
              f"[{r['Min (%)']:.2f}, {r['Max (%)']:.2f}]  "
              f"rank-first {r['Times ranked first (of 10)']}/10  "
              f"vs Full {r['Mean diff vs Full (pp)']:+.2f} ± "
              f"{r['SD diff vs Full (pp)']:.2f}")

    print("\n[2] So với bảng một partition của báo cáo (seed 42, CV tuned):")
    for _, r in out.iterrows():
        print(f"    {r['Configuration']:32s} repo "
              f"{r['Repo one-partition CV tuned (%, seed 42)']:6.2f}  "
              f"recomputed {per_seed[r['Configuration']][0]:6.2f}  "
              f"Δ {r['Delta at seed 42 vs repo (pp)']:+.2f}")

    # Cross-check full map với nested_repeats_results.csv: cùng protocol C-only.
    rep_path = config.RESULTS_READ_DIR / "nested_repeats_results.csv"
    if rep_path.exists():
        rep = pd.read_csv(rep_path)
        hit = rep[rep["Model"] == "Quantum (C only)"]
        if len(hit):
            import ast
            ref = np.array(ast.literal_eval(
                hit.iloc[0]["Per-seed means"]), dtype=float)
            print(f"\n[3] Cross-check full map vs nested_repeats.csv "
                  f"'Quantum (C only)': max |Δ| = "
                  f"{float(np.max(np.abs(full_vals - ref))):.4f} pp")

    print(f"\nThời gian chạy: {time.perf_counter() - t0:.1f} s")
    print(f"Xong. Kết quả ghi vào {config.RESULTS_DIR}")


if __name__ == "__main__":
    main()
