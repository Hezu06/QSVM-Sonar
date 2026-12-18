"""Đối chứng cổ điển cho BTQK: trung bình 6 RBF trên 6 khối 10 chiều.

BTQK (block-wise quantum kernel) chia 60 đặc trưng thành 6 khối 10 chiều, chạy
một mạch 10 qubit cho mỗi khối và lấy **trung bình cộng** 6 kernel. Câu hỏi mà
reviewer đặt ra là: nếu một kernel cổ điển cùng cấu trúc — trung bình 6 RBF
10 chiều — cũng đạt ~78%, thì phần "thu hẹp một nửa" là do **chia khối**, không
phải do lượng tử.

Module này chạy đúng giao thức của ``run_ablations.btqk_nested``: outer 5-fold
(seed 42), inner 5-fold (seed 7), C ∈ {1, 2}, cùng 60 đặc trưng
StandardScaler → MinMax([0, pi]). Kernel mỗi khối là RBF với
gamma = 1 / (10 * var(block)) (gamma='scale' cục bộ); không tune gamma, đúng
như BTQK không tune gamma.

Chạy:  python -m sonar_qsvm.block_control
Xuất:  results/block_control_results.csv
"""

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score
from sklearn.metrics.pairwise import rbf_kernel
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from sklearn.svm import SVC

from . import config, data

C_GRID = [1.0, 2.0]          # đúng lưới BTQK nested
C_GRID_FULL = config.QUANTUM_C_GRID


def _prep(Xtr, Xva):
    s = StandardScaler().fit(Xtr)
    m = MinMaxScaler((0, np.pi)).fit(s.transform(Xtr))
    return m.transform(s.transform(Xtr)), m.transform(s.transform(Xva))


def _block_kernel(A, B, mode="average"):
    """Trung bình (hoặc tích) 6 RBF trên 6 khối 10 chiều."""
    ks = []
    for b in range(config.N_BLOCKS):
        sl = slice(b * config.QUBITS_PER_BLOCK,
                   (b + 1) * config.QUBITS_PER_BLOCK)
        g = 1.0 / (config.QUBITS_PER_BLOCK * A[:, sl].var())
        ks.append(rbf_kernel(A[:, sl], B[:, sl], gamma=g))
    ks = np.stack(ks)
    return ks.mean(axis=0) if mode == "average" else ks.prod(axis=0)


def _single_rbf(A, B):
    g = 1.0 / (A.shape[1] * A.var())
    return rbf_kernel(A, B, gamma=g)


def _nested(mode, c_grid):
    X, y = data.load_raw()
    split = data.make_split(X, y)
    outer = StratifiedKFold(config.N_SPLITS, shuffle=True,
                            random_state=config.RANDOM_STATE)
    inner = StratifiedKFold(config.INNER_SPLITS, shuffle=True,
                            random_state=config.INNER_SEED)
    scores, picks = [], []
    fn = _single_rbf if mode == "single" else (
        lambda A, B: _block_kernel(A, B, mode))
    for tr, va in outer.split(split.X_train_raw, split.y_train):
        A, B = _prep(split.X_train_raw[tr], split.X_train_raw[va])
        yt = split.y_train[tr]
        K, K_va = fn(A, A), fn(B, A)
        best = (-1.0, c_grid[0])
        for c in c_grid:
            m = float(np.mean([
                accuracy_score(yt[iv], SVC(kernel="precomputed", C=c).fit(
                    K[np.ix_(it, it)], yt[it]).predict(K[np.ix_(iv, it)]))
                for it, iv in inner.split(K, yt)]))
            if m > best[0]:
                best = (m, c)
        picks.append(best[1])
        scores.append(accuracy_score(
            split.y_train[va], SVC(kernel="precomputed", C=best[1]).fit(
                K, yt).predict(K_va)) * 100)
    return scores, picks


def main():
    print(config.SEP)
    print("  ĐỐI CHỨNG CỔ ĐIỂN CHO BTQK (6 khối × 10 chiều)")
    print(config.SEP)
    rows = []
    for name, mode, grid in [
        ("Block RBF (average), C∈{1,2}", "average", C_GRID),
        ("Block RBF (product), C∈{1,2}", "product", C_GRID),
        ("Block RBF (average), C full grid", "average", C_GRID_FULL),
        ("Single RBF 60-D (gamma=scale), C∈{1,2}", "single", C_GRID),
    ]:
        scores, picks = _nested(mode, grid)
        rows.append({
            "Model": name,
            "Nested CV Mean (%)": round(float(np.mean(scores)), 2),
            "Nested CV SD (%)": round(float(np.std(scores)), 2),
            "Folds": str([round(s, 2) for s in scores]),
            "Picks": str(picks),
        })
        print(f"  {name:40s} {rows[-1]['Nested CV Mean (%)']:6.2f} "
              f"± {rows[-1]['Nested CV SD (%)']:.2f}")
    pd.DataFrame(rows).to_csv(
        config.RESULTS_DIR / "block_control_results.csv", index=False)
    print(f"Xong. Kết quả ghi vào {config.RESULTS_DIR}")


if __name__ == "__main__":
    main()
