"""Repeated nested CV cho các baseline 60 chiều và BTQK (10 partition).

Bảng 4.9 so sánh quantum 6 qubit với χ², Laplacian và BTQK trên đủ 60 đặc
trưng. Các con số đó cũng chỉ đến từ một partition (seed 42), nên cùng lý do
với ``nested_repeats.py``: cần lặp 10 partition và báo mean ± sd.

Module này chạy:
  - χ² và Laplacian (60-D) — nested, chọn (gamma, C) trong inner fold
  - BTQK (6 khối × 10 qubit) — nested, chọn C trong inner fold
  - Block RBF (trung bình 6 RBF 10-D) — đối chứng cổ điển cho BTQK
  - Single RBF 60-D (gamma=scale) — baseline một tham số

Chạy:  python -m sonar_qsvm.nested_repeats_60d
Xuất:  results/nested_repeats_60d_results.csv
       results/nested_repeats_60d_long.csv
"""

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score
from sklearn.metrics.pairwise import rbf_kernel
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from sklearn.svm import SVC

from . import config, data
from .full_dim import KERNELS, _prepare
from .quantum_kernel import block_kernel

SEEDS = list(range(config.RANDOM_STATE, config.RANDOM_STATE + 10))


def _nested_hist(split, name, seed):
    fn, gammas, Cs = KERNELS[name]
    hist = name == "chi2"
    outer = StratifiedKFold(config.N_SPLITS, shuffle=True, random_state=seed)
    inner = StratifiedKFold(config.INNER_SPLITS, shuffle=True,
                            random_state=config.INNER_SEED)
    scores = []
    for tr, va in outer.split(split.X_train_raw, split.y_train):
        A, B = _prepare(split.X_train_raw[tr], split.X_train_raw[va], hist)
        yt, yv = split.y_train[tr], split.y_train[va]
        best = (-1.0, None)
        for g in gammas:
            K = fn(A, A, g)
            for C in Cs:
                m = float(np.mean([
                    accuracy_score(yt[iv], SVC(kernel="precomputed", C=C).fit(
                        K[np.ix_(it, it)], yt[it]).predict(K[np.ix_(iv, it)]))
                    for it, iv in inner.split(K, yt)]))
                if m > best[0]:
                    best = (m, (g, C))
        g, C = best[1]
        scores.append(accuracy_score(
            yv, SVC(kernel="precomputed", C=C).fit(
                fn(A, A, g), yt).predict(fn(B, A, g))) * 100)
    return scores


def _nested_btqk(split, seed):
    outer = StratifiedKFold(config.N_SPLITS, shuffle=True, random_state=seed)
    inner = StratifiedKFold(config.INNER_SPLITS, shuffle=True,
                            random_state=config.INNER_SEED)
    scores = []
    for tr, va in outer.split(split.X_train_raw, split.y_train):
        s60 = StandardScaler().fit(split.X_train_raw[tr])
        a60 = MinMaxScaler((0, np.pi)).fit(s60.transform(split.X_train_raw[tr]))
        A = a60.transform(s60.transform(split.X_train_raw[tr]))
        B = a60.transform(s60.transform(split.X_train_raw[va]))
        Kall = block_kernel(A, np.vstack([A, B]))[1]
        K, K_va = Kall[:len(A)], Kall[len(A):]
        yt = split.y_train[tr]
        best = (-1.0, 1.0)
        for C in [1.0, 2.0]:
            m = float(np.mean([
                accuracy_score(yt[iv], SVC(kernel="precomputed", C=C).fit(
                    K[np.ix_(it, it)], yt[it]).predict(K[np.ix_(iv, it)]))
                for it, iv in inner.split(K, yt)]))
            if m > best[0]:
                best = (m, C)
        scores.append(accuracy_score(
            split.y_train[va], SVC(kernel="precomputed", C=best[1]).fit(
                K, yt).predict(K_va)) * 100)
    return scores


def _block_rbf(A, B, mode="average"):
    ks = []
    for b in range(config.N_BLOCKS):
        sl = slice(b * config.QUBITS_PER_BLOCK,
                   (b + 1) * config.QUBITS_PER_BLOCK)
        g = 1.0 / (config.QUBITS_PER_BLOCK * A[:, sl].var())
        ks.append(rbf_kernel(A[:, sl], B[:, sl], gamma=g))
    ks = np.stack(ks)
    return ks.mean(axis=0) if mode == "average" else ks.prod(axis=0)


def _nested_block(split, seed, mode="average"):
    outer = StratifiedKFold(config.N_SPLITS, shuffle=True, random_state=seed)
    inner = StratifiedKFold(config.INNER_SPLITS, shuffle=True,
                            random_state=config.INNER_SEED)
    scores = []
    for tr, va in outer.split(split.X_train_raw, split.y_train):
        s = StandardScaler().fit(split.X_train_raw[tr])
        m = MinMaxScaler((0, np.pi)).fit(s.transform(split.X_train_raw[tr]))
        A = m.transform(s.transform(split.X_train_raw[tr]))
        B = m.transform(s.transform(split.X_train_raw[va]))
        K, K_va = _block_rbf(A, A, mode), _block_rbf(B, A, mode)
        yt = split.y_train[tr]
        best = (-1.0, 1.0)
        for C in [1.0, 2.0]:
            sc = float(np.mean([
                accuracy_score(yt[iv], SVC(kernel="precomputed", C=C).fit(
                    K[np.ix_(it, it)], yt[it]).predict(K[np.ix_(iv, it)]))
                for it, iv in inner.split(K, yt)]))
            if sc > best[0]:
                best = (sc, C)
        scores.append(accuracy_score(
            split.y_train[va], SVC(kernel="precomputed", C=best[1]).fit(
                K, yt).predict(K_va)) * 100)
    return scores


def _nested_single_rbf(split, seed):
    outer = StratifiedKFold(config.N_SPLITS, shuffle=True, random_state=seed)
    inner = StratifiedKFold(config.INNER_SPLITS, shuffle=True,
                            random_state=config.INNER_SEED)
    scores = []
    for tr, va in outer.split(split.X_train_raw, split.y_train):
        s = StandardScaler().fit(split.X_train_raw[tr])
        m = MinMaxScaler((0, np.pi)).fit(s.transform(split.X_train_raw[tr]))
        A = m.transform(s.transform(split.X_train_raw[tr]))
        B = m.transform(s.transform(split.X_train_raw[va]))
        g = 1.0 / (A.shape[1] * A.var())
        K, K_va = rbf_kernel(A, A, gamma=g), rbf_kernel(B, A, gamma=g)
        yt = split.y_train[tr]
        best = (-1.0, 1.0)
        for C in [1.0, 2.0]:
            sc = float(np.mean([
                accuracy_score(yt[iv], SVC(kernel="precomputed", C=C).fit(
                    K[np.ix_(it, it)], yt[it]).predict(K[np.ix_(iv, it)]))
                for it, iv in inner.split(K, yt)]))
            if sc > best[0]:
                best = (sc, C)
        scores.append(accuracy_score(
            split.y_train[va], SVC(kernel="precomputed", C=best[1]).fit(
                K, yt).predict(K_va)) * 100)
    return scores


def main():
    print(config.SEP)
    print("  REPEATED NESTED CV — 60-D + BTQK, 10 partition")
    print(config.SEP)
    X, y = data.load_raw()
    split = data.make_split(X, y)

    models = [
        ("χ² (60-D)", lambda s: _nested_hist(split, "chi2", s)),
        ("Laplacian (60-D)", lambda s: _nested_hist(split, "laplacian", s)),
        ("BTQK (6×10 qubit)", lambda s: _nested_btqk(split, s)),
        ("Block RBF (average, 6×10-D)",
         lambda s: _nested_block(split, s, "average")),
        ("Single RBF 60-D (gamma=scale)", lambda s: _nested_single_rbf(split, s)),
    ]

    rows, long = [], []
    for name, fn in models:
        per_seed = []
        for seed in SEEDS:
            folds = fn(seed)
            m = float(np.mean(folds))
            per_seed.append(m)
            long.append({"Model": name, "Seed": seed,
                         "Nested CV Mean (%)": round(m, 2),
                         "Nested CV SD within seed (%)": round(float(np.std(folds)), 2)})
            print(f"  {name:34s} seed={seed}  {m:6.2f}", flush=True)
        rows.append({
            "Model": name,
            "Mean across seeds (%)": round(float(np.mean(per_seed)), 2),
            "SD across seeds (%)": round(float(np.std(per_seed)), 2),
            "Min (%)": round(float(np.min(per_seed)), 2),
            "Max (%)": round(float(np.max(per_seed)), 2),
            "Per-seed means": str([round(v, 2) for v in per_seed]),
        })
        print(f"  => {name:34s} {rows[-1]['Mean across seeds (%)']:6.2f} "
              f"± {rows[-1]['SD across seeds (%)']:4.2f}", flush=True)

    pd.DataFrame(rows).to_csv(
        config.RESULTS_DIR / "nested_repeats_60d_results.csv", index=False)
    pd.DataFrame(long).to_csv(
        config.RESULTS_DIR / "nested_repeats_60d_long.csv", index=False)
    print(f"Xong. Kết quả ghi vào {config.RESULTS_DIR}")


if __name__ == "__main__":
    main()
