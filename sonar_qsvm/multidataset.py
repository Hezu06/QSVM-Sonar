"""Benchmark đa dataset: quantum kernel vs classical, nhãn theo quy tắc cổ điển.

Vì sao cần module này. Kết luận "quantum không vượt classical" trên Sonar có thể
bị nghi là do một dataset, một split, hoặc do chính bước PCA-6. Module này kiểm
tra ba điều đó trên bốn dataset, trong đó ba dataset tổng hợp và một dataset thật
(Ionosphere — radar, cùng miền với Sonar nhưng khác nguồn và khác số đặc trưng).

Nguyên tắc chống vòng tròn (quan trọng nhất). Nhãn của cả ba dataset tổng hợp được
định nghĩa bằng một quy tắc hình học cổ điển, KHÔNG bằng một quan sát lượng tử
trên chính feature map đang được đánh giá:

    Two-Curves : nhãn = điểm gần đường cong nào hơn trong hai đường hình sin
    XOR        : nhãn = sign(x0 * x1)
    Two-Moons  : nhãn = hai nửa đường tròn lồng nhau (sklearn make_moons)

Nếu nhãn được định nghĩa bằng một observable của chính mạch lượng tử thì quantum
thắng gần như theo định nghĩa, và kết quả không nói gì về bài toán. Đó là lý do
các dataset ở đây đều dùng quy tắc cổ điển.

Giao thức. Nested CV: outer 5-fold (seed 42) để chấm điểm, inner 5-fold (seed 7)
trên phần outer-train để chọn hyperparameter. Cả ba mô hình nhận cùng không gian
đặc trưng 6 chiều (PCA → MinMax [0, π] → pad 0). Quantum tune (α, C) — đúng vai
trò bandwidth của α, tương ứng (C, γ) của RBF — thay vì chỉ tune C như bản trước.
Việc chọn trên inner fold, không phải trên fold chấm điểm, là điểm khác so với
lần chạy thăm dò trước đây (tune trực tiếp trên fold validation); cách cũ cho
cả hai mô hình một "đường bao trên" lạc quan và không dùng được để kết luận.

Chạy:  python -m sonar_qsvm.multidataset
Xuất:  results/multidataset_benchmark.csv
"""

import numpy as np
import pandas as pd
from sklearn.datasets import make_moons
from sklearn.metrics import accuracy_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from . import config, evaluation
from .preprocessing import Preprocessor
from .quantum_kernel import gram, states

# ---------------------------------------------------------------- datasets

def two_curves(n=300, n_harm=2, d=6, seed=0):
    """Hai đường hình sin; nhãn = gần đường nào hơn.

    ``n_harm`` điều khiển độ phức tạp Fourier của biên: số hài càng cao, biên
    càng dao động nhanh, và một kernel băng thông rộng càng có lợi. Đây là biến
    điều khiển độ phức tạp của bài toán, không phải nhiễu.
    """
    rng = np.random.default_rng(seed)
    X = rng.uniform(0, 1, size=(n, d))
    t = X[:, 0]

    def curve(t, phase):
        s = np.zeros_like(t)
        for k in range(1, n_harm + 1):
            s += np.sin(2 * np.pi * k * t + phase) / k
        return s / (np.abs(s).max() + 1e-12)

    c1, c2 = curve(t, 0.0), curve(t, np.pi / 2)
    own = (X[:, 1] - 0.5) * 2          # tung độ của chính điểm
    y = np.where(np.abs(own - c1) < np.abs(own - c2), 1, -1)
    return X, y


def xor_data(n=300, d=6, noise=0.10, seed=1):
    """Nhãn = sign(x0 * x1); các chiều còn lại là nhiễu đều."""
    rng = np.random.default_rng(seed)
    X = rng.uniform(-1, 1, size=(n, d))
    y = np.sign(X[:, 0] * X[:, 1])
    flip = rng.random(n) < noise
    y[flip] *= -1
    return X, y.astype(int)


def moons_data(n=300, noise=0.15, seed=2):
    """Hai nửa đường tròn lồng nhau; chỉ có 2 đặc trưng nên phải pad lên 6."""
    X, y = make_moons(n_samples=n, noise=noise, random_state=seed)
    return X, np.where(y == 1, 1, -1)


def ionosphere():
    """Radar thật (351 mẫu, 34 đặc trưng). Cần mạng ở lần tải đầu tiên."""
    from sklearn.datasets import fetch_openml
    ds = fetch_openml(name="ionosphere", version=1, as_frame=False)
    X = np.asarray(ds.data, dtype=float)
    return X, np.where(ds.target == "g", 1, -1)


# ---------------------------------------------------------------- giao thức

def _pad6(A):
    """Pad 0 cho đủ 6 chiều — 6 qubit luôn được dùng, kể cả khi d < 6.

    Cả quantum và classical đều nhận mảng đã pad, nên không bên nào được lợi
    từ việc có thêm chiều (các chiều pad là hằng số 0 với mọi mẫu).
    """
    if A.shape[1] >= config.N_QUBITS:
        return A
    return np.hstack([A, np.zeros((len(A), config.N_QUBITS - A.shape[1]))])


def _select(make_score, grid):
    """Chọn cấu hình theo điểm inner-CV trung bình; trả về cấu hình tốt nhất."""
    return max(grid, key=make_score)


def evaluate(X, y, name, kind="synthetic (classical rule)"):
    """Nested CV cho quantum / RBF / linear trên cùng không gian 6 chiều."""
    outer = StratifiedKFold(config.N_SPLITS, shuffle=True,
                            random_state=config.RANDOM_STATE)
    inner = StratifiedKFold(config.INNER_SPLITS, shuffle=True,
                            random_state=config.INNER_SEED)

    q_scores, r_scores, l_scores = [], [], []
    q_pick, r_pick, l_pick = [], [], []
    n_pc = min(config.N_QUBITS, X.shape[1])

    for tr, va in outer.split(X, y):
        prep = Preprocessor(n_components=n_pc).fit(X[tr])
        A, B = _pad6(prep.transform(X[tr])), _pad6(prep.transform(X[va]))
        yt, yv = y[tr], y[va]

        inner_idx = list(inner.split(A, yt))

        # Quantum: mỗi alpha một Gram; inner chọn (alpha, C). Đây là ngân sách
        # đối xứng với RBF (C, gamma); bản trước chỉ tune C nên bất đối xứng.
        q_cache = {}
        for a in config.ALPHA_MULTIPLIERS:
            pa = Preprocessor(n_components=n_pc, alpha=a).fit(X[tr])
            Aa = _pad6(pa.transform(X[tr]))
            Ba = _pad6(pa.transform(X[va]))
            SA = states(Aa)
            q_cache[a] = (Aa, Ba, gram(SA), gram(SA, states(Ba)))

        def inner_q(ac):
            a, C = ac
            KA = q_cache[a][2]
            return float(np.mean([
                accuracy_score(yt[iv], SVC(kernel="precomputed", C=C).fit(
                    KA[np.ix_(it, it)], yt[it]).predict(KA[np.ix_(iv, it)]))
                for it, iv in inner_idx]))

        def inner_c(C, **kw):
            return float(np.mean([
                accuracy_score(yt[iv], SVC(C=C, **kw).fit(
                    A[it], yt[it]).predict(A[iv]))
                for it, iv in inner_idx]))

        best_a, best_q = _select(
            inner_q,
            [(a, c) for a in config.ALPHA_MULTIPLIERS
             for c in config.QUANTUM_C_GRID])
        best_r = _select(lambda p: inner_c(p[0], **p[1]),
                         [(C, dict(kernel="rbf", gamma=g))
                          for C in config.RBF_C_GRID for g in config.RBF_GAMMA_GRID])
        best_l = _select(lambda C: inner_c(C, kernel="linear"),
                         config.LINEAR_C_GRID)

        q_pick.append(f"alpha={best_a:g}pi, C={best_q}")
        r_pick.append(f"C={best_r[0]},gamma={best_r[1]['gamma']}")
        l_pick.append(best_l)

        KA, KB = q_cache[best_a][2], q_cache[best_a][3]
        q_scores.append(accuracy_score(
            yv, SVC(kernel="precomputed", C=best_q).fit(KA, yt).predict(KB)) * 100)
        r_scores.append(accuracy_score(
            yv, SVC(C=best_r[0], **best_r[1]).fit(A, yt).predict(B)) * 100)
        l_scores.append(accuracy_score(
            yv, SVC(C=best_l, kernel="linear").fit(A, yt).predict(B)) * 100)

    t = evaluation.paired_t(q_scores, r_scores)
    row = {
        "Dataset": name,
        "Type": kind,
        "n": len(y),
        "d (raw)": X.shape[1],
        "d (used)": n_pc,
        "Quantum (%)": round(float(np.mean(q_scores)), 2),
        "Quantum SD": round(float(np.std(q_scores)), 2),
        "RBF (%)": round(float(np.mean(r_scores)), 2),
        "RBF SD": round(float(np.std(r_scores)), 2),
        "Linear (%)": round(float(np.mean(l_scores)), 2),
        "Linear SD": round(float(np.std(l_scores)), 2),
        "Quantum - RBF (pp)": round(float(np.mean(q_scores) - np.mean(r_scores)), 2),
        "Paired t p": t.get("p_raw", ""),
        "Quantum picks (alpha,C)": str(q_pick),
        "RBF picks": str(r_pick),
        "Linear picks (C)": str(l_pick),
    }
    print(f"    {name:32s} n={len(y):4d} d={X.shape[1]:2d}->{n_pc}  "
          f"Q {row['Quantum (%)']:6.2f}  RBF {row['RBF (%)']:6.2f}  "
          f"Lin {row['Linear (%)']:6.2f}  Δ {row['Quantum - RBF (pp)']:+6.2f}  "
          f"p={row['Paired t p']}", flush=True)
    return row


def evaluate_rbf_34d(X, y):
    """RBF trên đủ 34 đặc trưng Ionosphere — đối chứng cho PCA-6.

    Bảng chính giữ mọi mô hình trên 6 PC để so cùng một đầu vào. Nhưng điều đó
    che mất cái giá của PCA-6: RBF cổ điển có thể dùng đủ 34 chiều, quantum thì
    không. Hàng này đo RBF trên 34 chiều để lượng hoá khoảng cách đó.
    """
    outer = StratifiedKFold(config.N_SPLITS, shuffle=True,
                            random_state=config.RANDOM_STATE)
    inner = StratifiedKFold(config.INNER_SPLITS, shuffle=True,
                            random_state=config.INNER_SEED)
    gammas = ["scale", 1e-3, 3e-3, 1e-2, 3e-2, 0.1, 0.3]
    scores = []
    for tr, va in outer.split(X, y):
        s = StandardScaler().fit(X[tr])
        A, B = s.transform(X[tr]), s.transform(X[va])
        yt, yv = y[tr], y[va]
        best = (-1.0, None)
        for C in config.RBF_C_GRID:
            for g in gammas:
                m = float(np.mean([
                    accuracy_score(yt[iv], SVC(kernel="rbf", C=C, gamma=g).fit(
                        A[it], yt[it]).predict(A[iv]))
                    for it, iv in inner.split(A, yt)]))
                if m > best[0]:
                    best = (m, (C, g))
        C, g = best[1]
        scores.append(accuracy_score(
            yv, SVC(kernel="rbf", C=C, gamma=g).fit(A, yt).predict(B)) * 100)
    return float(np.mean(scores)), float(np.std(scores))


def _holm(pvals):
    """Holm step-down; giữ thứ tự đầu vào."""
    p = np.asarray(pvals, float)
    m = len(p)
    order = np.argsort(p)
    adj = np.empty(m)
    prev = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, (m - rank) * p[idx])
        val = max(val, prev)
        adj[idx] = val
        prev = val
    return adj


def main():
    print(config.SEP)
    print("  BENCHMARK ĐA DATASET (nested CV, nhãn theo quy tắc cổ điển)")
    print(config.SEP)

    rows = []
    for nh in (1, 2, 4):
        X, y = two_curves(n=300, n_harm=nh)
        rows.append(evaluate(X, y, f"Two-Curves (harmonic {nh})"))

    X, y = xor_data(n=300, d=6)
    rows.append(evaluate(X, y, "XOR d=6 (4 noise dims)"))

    X, y = xor_data(n=300, d=2)
    rows.append(evaluate(X, y, "XOR d=2 (control)"))

    X, y = moons_data(n=300)
    rows.append(evaluate(X, y, "Two-Moons d=2 (control)"))

    try:
        X, y = ionosphere()
        rows.append(evaluate(X, y, "Ionosphere (radar)", kind="real data"))
        m34, s34 = evaluate_rbf_34d(X, y)
        pd.DataFrame([{
            "Model": "RBF 34-D (Ionosphere, no PCA)",
            "Nested CV Mean (%)": round(m34, 2),
            "Nested CV SD (%)": round(s34, 2),
        }]).to_csv(config.RESULTS_DIR / "ionosphere_34d_control.csv", index=False)
        print(f"    RBF 34-D (Ionosphere) {m34:.2f} ± {s34:.2f}")
    except Exception as exc:                      # mạng / cache sklearn
        print(f"    Ionosphere bỏ qua: {exc}")

    df = pd.DataFrame(rows)
    p = pd.to_numeric(df["Paired t p"], errors="coerce")
    df["p (Holm, 7)"] = [round(float(v), 4) if pd.notna(v) else ""
                         for v in _holm(p.fillna(1.0))]
    df.to_csv(config.RESULTS_DIR / "multidataset_benchmark.csv", index=False)

    n_win = int((df["Quantum - RBF (pp)"] > 0).sum())
    print(f"\n  Quantum thắng {n_win}/{len(df)} dataset "
          f"(chênh lệch trung bình "
          f"{df['Quantum - RBF (pp)'].mean():+.2f} pp)")
    print(f"Xong. Kết quả ghi vào {config.RESULTS_DIR}")


if __name__ == "__main__":
    main()
