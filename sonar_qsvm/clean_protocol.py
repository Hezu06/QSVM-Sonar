"""Clean nested protocol, flat-grid selection bias, H6-10p and H11 pooled bootstrap.

Vì sao cần module này
---------------------
Bảng headline 10 partition trước đây (``nested_repeats.py``) fit
StandardScaler -> PCA(6) -> MinMax[0, pi] MỘT LẦN trên outer-train rồi tái dùng
bộ biến đổi đó cho cả 5 inner fold. Inner-validation là một phần của outer-train,
nên nó đã góp mặt vào scaler/PCA dùng để chọn hyperparameter: điểm outer vẫn
sạch, nhưng thủ tục chọn có thể lạc quan.

Protocol sạch ở đây (TASK A): với MỖI inner split, fit lại toàn bộ pipeline trên
inner-train, transform inner-train/inner-validation, chọn hyperparameter trên
inner-validation; sau đó fit lại pipeline trên toàn bộ outer-train, huấn luyện
cấu hình đã chọn, chấm outer-validation. State vector lượng tử được tính lại từ
inner-train đã transform của chính split đó, không tái dùng state outer-train.

Tăng tốc: state vector của đúng hai feature map (RY + các khối ZZ) được tính
bằng công thức giải tích thay vì gọi QNode từng mẫu. Công thức này cho CÙNG state
vector như PennyLane (kiểm tra chéo mỗi lần chạy, sai khác ~1e-15) và tái tạo
đúng từng fold/pick của implementation PennyLane trên seed 42; đây thuần tuý là
tăng tốc, không đổi kernel. Nhờ vậy Quantum (alpha,C) — 6 alpha x 6 C, cần một
bộ state riêng cho mỗi alpha — chạy được đủ 10 partition.

TASK B: flat-grid — cùng 5 fold, chọn hyperparameter trên chính các fold dùng để
báo cáo (không inner CV). Đây là tham chiếu cho selection bias, không phải ước
lượng không thiên lệch.

TASK C: H6-10p — họ 5 so sánh khai báo trước, paired differences ở mức FOLD
(10 partition x 5 outer fold = 50), corrected resampled t-test của Nadeau &
Bengio với factor 1/(k*r) + n_test/n_train, df = k*r - 1, Holm step-down.

TASK D: H11 pooled bootstrap — mỗi mẫu trong 145 mẫu train có đúng một dự đoán
out-of-fold trong mỗi partition; lấy trung bình correctness qua 10 partition,
bootstrap 10.000 lần trên 145 mẫu (paired theo mẫu), percentile 2.5/97.5. Đây
mới là khoảng data-sampling cho một chênh lệch cặp; KHÔNG dùng 1 SE của một
accuracy (±3.5 điểm) và không dùng t-CI trên 10 partition mean.

Chạy:
    python -m sonar_qsvm.clean_protocol --stage clean   # TASK A
    python -m sonar_qsvm.clean_protocol --stage flat    # TASK B
    python -m sonar_qsvm.clean_protocol --stage post    # TASK C + D từ CSV
    python -m sonar_qsvm.clean_protocol                 # cả ba

Xuất (tất cả là file mới):
    results/clean_protocol_results.csv
    results/clean_protocol_predictions.csv
    results/clean_protocol_picks.csv
    results/clean_protocol_validation.csv   (đối chiếu inner_refit_sensitivity)
    results/flat_repeats_clean.csv
    results/flat_repeats_clean_summary.csv
    results/h6_10p_results.csv
    results/h11_pooled_bootstrap.csv
"""

import argparse
import time

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import accuracy_score
from sklearn.model_selection import StratifiedKFold
from sklearn.svm import SVC

from . import config, data
from .models import linear_grid, poly_grid, rbf_grid
from .preprocessing import Preprocessor
from .quantum_kernel import (feature_map, feature_map_ring2, gram,
                             states as pennylane_states)

SEEDS = list(range(config.RANDOM_STATE, config.RANDOM_STATE + 10))
N_BOOT = 10_000
BOOTSTRAP_SEED = 20261216
MATCHED_GAMMA = 1.30          # CKA-matched bandwidth của full map (1.309 -> 1.30)

CLEAN_RESULTS = config.RESULTS_DIR / "clean_protocol_results.csv"
CLEAN_PREDICTIONS = config.RESULTS_DIR / "clean_protocol_predictions.csv"
CLEAN_PICKS = config.RESULTS_DIR / "clean_protocol_picks.csv"
CLEAN_VALIDATION = config.RESULTS_DIR / "clean_protocol_validation.csv"
FLAT_RESULTS = config.RESULTS_DIR / "flat_repeats_clean.csv"
FLAT_SUMMARY = config.RESULTS_DIR / "flat_repeats_clean_summary.csv"
H6_RESULTS = config.RESULTS_DIR / "h6_10p_results.csv"
H11_RESULTS = config.RESULTS_DIR / "h11_pooled_bootstrap.csv"


# --------------------------------------------------------------------- models
def _c_grid():
    return [{"C": c} for c in config.QUANTUM_C_GRID]


def _rbf_fixed_grid(gamma):
    return [{"C": c, "gamma": gamma} for c in config.RBF_C_GRID]


def model_specs(include_optional=True):
    """Danh sách model theo thứ tự chạy.

    Năm model bắt buộc đứng đầu. Hai RBF C-only ở gamma=4.00/2.00 là model hỗ
    trợ cho các đối chứng ring của H11 (rẻ: chỉ 6 giá trị C). Ring và alpha,C
    là tuỳ chọn, chạy sau cùng vì đắt (mỗi alpha cần một bộ state riêng).
    """
    specs = [
        {"name": "Quantum (C only)", "kind": "quantum",
         "circuit": feature_map, "grid": _c_grid()},
        {"name": "RBF tuned (C,gamma)", "kind": "sklearn",
         "kernel": "rbf", "grid": rbf_grid()},
        {"name": "RBF C only gamma=1.30", "kind": "sklearn",
         "kernel": "rbf", "grid": _rbf_fixed_grid(MATCHED_GAMMA)},
        {"name": "Polynomial (d,C,gamma)", "kind": "sklearn",
         "kernel": "poly", "grid": poly_grid()},
        {"name": "Linear (C)", "kind": "sklearn",
         "kernel": "linear", "grid": linear_grid()},
        {"name": "RBF C only gamma=4.00", "kind": "sklearn",
         "kernel": "rbf", "grid": _rbf_fixed_grid(4.00)},
        {"name": "RBF C only gamma=2.00", "kind": "sklearn",
         "kernel": "rbf", "grid": _rbf_fixed_grid(2.00)},
    ]
    if include_optional:
        specs += [
            {"name": "Ring ZZ 2 reps (C only)", "kind": "quantum",
             "circuit": feature_map_ring2, "grid": _c_grid()},
            {"name": "Quantum (alpha,C)", "kind": "quantum_alpha",
             "circuit": feature_map,
             "alphas": list(config.ALPHA_MULTIPLIERS), "grid": _c_grid()},
        ]
    return specs


REQUIRED_MODELS = [
    "Quantum (C only)",
    "RBF tuned (C,gamma)",
    "RBF C only gamma=1.30",
    "Polynomial (d,C,gamma)",
    "Linear (C)",
]


# --------------------------------------------------------------- statevector
# Hai feature map ở đây chỉ gồm RY và các khối CNOT-RZ-CNOT (ZZ). Trạng thái có
# dạng đóng: biên độ là tích cos/sin của lớp RY, pha là tổng các pha ZZ
# exp(-i/2 * x_i x_j * Z_i Z_j). Tính theo công thức này cho CÙNG state vector
# như PennyLane (kiểm tra chéo ở _check_state_backend, sai khác ~1e-15) nhưng
# nhanh hơn ~100 lần, đủ để chạy Quantum (alpha,C) với 6 alpha x 6 C trên 10
# partition. Không sửa quantum_kernel.py; đây là tái cài đặt độc lập có kiểm tra.
_ADJACENT_PAIRS = [(i, i + 1) for i in range(config.N_QUBITS - 1)]
_RING_PAIRS = [(i, (i + 1) % config.N_QUBITS) for i in range(config.N_QUBITS)]


def _statevector_exact(X, circuit=feature_map):
    """State vector giải tích của feature map (wire 0 là bit cao nhất)."""
    if circuit is feature_map:
        pairs, reps = _ADJACENT_PAIRS, 1
    elif circuit is feature_map_ring2:
        pairs, reps = _RING_PAIRS, 2
    else:
        raise ValueError(f"Không hỗ trợ circuit {circuit}")

    X = np.asarray(X, dtype=float)
    n, d = X.shape
    dim = 1 << d
    bits = ((np.arange(dim)[:, None] >> np.arange(d - 1, -1, -1)) & 1)
    amp = np.ones((n, dim))
    for i in range(d):
        amp *= np.where(bits[:, i][None, :] == 1,
                        np.sin(X[:, i] / 2)[:, None],
                        np.cos(X[:, i] / 2)[:, None])
    sgn = (2 * bits - 1).astype(float)          # eigenvalue của Z
    phase = np.zeros((n, dim))
    for i, j in pairs:
        phase += (-0.5 * reps * (X[:, i] * X[:, j])[:, None]
                  * sgn[:, i][None, :] * sgn[:, j][None, :])
    return amp * np.exp(1j * phase)


def _states(X, circuit=feature_map):
    """Wrapper: dùng công thức giải tích đã kiểm tra thay cho vòng lặp QNode."""
    return _statevector_exact(X, circuit)


def _check_state_backend(n=4, tol=1e-9):
    """Kiểm tra chéo fast statevector vs PennyLane trên góc ngẫu nhiên."""
    rng = np.random.default_rng(20261216)
    X = rng.uniform(0, np.pi, size=(n, config.N_QUBITS))
    for circuit in (feature_map, feature_map_ring2):
        ref = pennylane_states(X, circuit)
        fast = _statevector_exact(X, circuit)
        err = float(np.abs(ref - fast).max())
        if err > tol:
            raise RuntimeError(
                f"Fast statevector lệch PennyLane ({err:.2e}) cho {circuit}")
        print(f"  state backend check {circuit.__name__}: max|diff| = {err:.1e}")


# ----------------------------------------------------------- inner selection
def _inner_folds(y):
    """5 inner fold stratified, seed 7 — giống nested_repeats."""
    inner = StratifiedKFold(config.INNER_SPLITS, shuffle=True,
                            random_state=config.INNER_SEED)
    return list(inner.split(np.zeros(len(y)), y))


def _select_sklearn(X_raw, y, grid, kernel):
    """Chọn trên inner-validation; mỗi inner split fit lại preprocessing.

    Hoà điểm lấy tổ hợp đứng trước trong grid (np.argmax trả max đầu tiên),
    đúng quy ước của evaluation._select_cached và inner_refit_sensitivity.
    """
    folds = _inner_folds(y)
    prepared = []
    for itr, iva in folds:
        prep = Preprocessor().fit(X_raw[itr])
        prepared.append((prep.transform(X_raw[itr]),
                         prep.transform(X_raw[iva]), itr, iva))
    scores = np.zeros(len(grid))
    for j, params in enumerate(grid):
        for A, B, itr, iva in prepared:
            pred = SVC(kernel=kernel, **params).fit(A, y[itr]).predict(B)
            scores[j] += accuracy_score(y[iva], pred)
    best = int(np.argmax(scores))
    return dict(grid[best]), float(scores[best] / len(folds))


def _select_quantum(X_raw, y, c_grid, circuit):
    """Như _select_sklearn nhưng kernel precomputed; state tính lại theo split."""
    folds = _inner_folds(y)
    prepared = []
    for itr, iva in folds:
        prep = Preprocessor().fit(X_raw[itr])
        A = prep.transform(X_raw[itr])
        B = prep.transform(X_raw[iva])
        S_A = _states(A, circuit)
        prepared.append((gram(S_A), gram(S_A, _states(B, circuit)), itr, iva))
    scores = np.zeros(len(c_grid))
    for j, c in enumerate(c_grid):
        for K_tr, K_va, itr, iva in prepared:
            pred = SVC(kernel="precomputed", C=c).fit(K_tr, y[itr]).predict(K_va)
            scores[j] += accuracy_score(y[iva], pred)
    best = int(np.argmax(scores))
    return {"C": float(c_grid[best])}, float(scores[best] / len(folds))


def _select_quantum_alpha(X_raw, y, alphas, c_grid, circuit):
    """Chọn (alpha, C); mỗi alpha cần Preprocessor/state riêng."""
    combos = [(a, c) for a in alphas for c in c_grid]
    scores = np.zeros(len(combos))
    folds = _inner_folds(y)
    for itr, iva in folds:
        for ai, a in enumerate(alphas):
            prep = Preprocessor(alpha=a).fit(X_raw[itr])
            A = prep.transform(X_raw[itr])
            B = prep.transform(X_raw[iva])
            S_A = _states(A, circuit)
            K_tr, K_va = gram(S_A), gram(S_A, _states(B, circuit))
            for ci, c in enumerate(c_grid):
                j = ai * len(c_grid) + ci
                pred = SVC(kernel="precomputed", C=c).fit(K_tr, y[itr]).predict(K_va)
                scores[j] += accuracy_score(y[iva], pred)
    best = int(np.argmax(scores))
    a, c = combos[best]
    return {"alpha": float(a), "C": float(c)}, float(scores[best] / len(folds))


# --------------------------------------------------------------- outer score
def _score_sklearn(X_raw, y, tr, va, params, kernel):
    prep = Preprocessor().fit(X_raw[tr])
    A = prep.transform(X_raw[tr])
    B = prep.transform(X_raw[va])
    pred = SVC(kernel=kernel, **params).fit(A, y[tr]).predict(B)
    return float(accuracy_score(y[va], pred) * 100), pred


def _score_quantum(X_raw, y, tr, va, params, circuit):
    prep = Preprocessor(alpha=float(params.get("alpha", 1.0))).fit(X_raw[tr])
    A = prep.transform(X_raw[tr])
    B = prep.transform(X_raw[va])
    S_A = _states(A, circuit)
    pred = SVC(kernel="precomputed", C=params["C"]).fit(
        gram(S_A), y[tr]).predict(gram(S_A, _states(B, circuit)))
    return float(accuracy_score(y[va], pred) * 100), pred


# ------------------------------------------------------------ one partition
def _run_clean_model(X_raw, y, spec, seed):
    """Một model trên một partition: trả về folds, picks, prediction rows."""
    outer = StratifiedKFold(config.N_SPLITS, shuffle=True, random_state=seed)
    folds, picks, rows = [], [], []
    for fold, (tr, va) in enumerate(outer.split(X_raw, y)):
        X_in, y_in = X_raw[tr], y[tr]
        kind = spec["kind"]
        if kind == "sklearn":
            best, inner_best = _select_sklearn(
                X_in, y_in, spec["grid"], spec["kernel"])
            acc, pred = _score_sklearn(
                X_raw, y, tr, va, best, spec["kernel"])
        elif kind == "quantum":
            best, inner_best = _select_quantum(
                X_in, y_in, [p["C"] for p in spec["grid"]], spec["circuit"])
            acc, pred = _score_quantum(
                X_raw, y, tr, va, best, spec["circuit"])
        elif kind == "quantum_alpha":
            best, inner_best = _select_quantum_alpha(
                X_in, y_in, spec["alphas"],
                [p["C"] for p in spec["grid"]], spec["circuit"])
            acc, pred = _score_quantum(
                X_raw, y, tr, va, best, spec["circuit"])
        else:
            raise ValueError(f"kind không hợp lệ: {kind}")

        folds.append(acc)
        picks.append({
            "Model": spec["name"], "Seed": seed, "Fold": fold,
            "Selected": str(best),
            "Inner val mean (%)": round(inner_best * 100, 2),
            "Outer fold acc (%)": round(acc, 2),
        })
        for i, idx in enumerate(va):
            rows.append({
                "Sample index": int(idx), "Model": spec["name"],
                "Seed": int(seed), "Fold": int(fold),
                "y_true": int(y[idx]), "y_pred": int(pred[i]),
            })
    return folds, picks, rows


def _summary_row(name, per_seed, runtime):
    return {
        "Model": name,
        "Mean across seeds (%)": round(float(np.mean(per_seed)), 2),
        "SD across seeds (%)": round(float(np.std(per_seed)), 2),
        "Min (%)": round(float(np.min(per_seed)), 2),
        "Max (%)": round(float(np.max(per_seed)), 2),
        "Per-seed means": str([round(v, 2) for v in per_seed]),
        "Runtime (s)": round(float(runtime), 1),
    }


def run_clean_stage(include_optional=True):
    """TASK A: clean nested protocol trên 10 partition, lưu từng model."""
    t_stage = time.perf_counter()
    X, y = data.load_raw()
    split = data.make_split(X, y)
    Xr, yr = split.X_train_raw, split.y_train
    print(config.SEP)
    print("  TASK A — CLEAN NESTED PROTOCOL (10 partitions, seeds 42..51)")
    print(config.SEP)
    print(f"  {len(yr)} train ({int((yr == 1).sum())} M / "
          f"{int((yr == -1).sum())} R); outer {config.N_SPLITS}-fold, "
          f"inner {config.INNER_SPLITS}-fold (seed {config.INNER_SEED})")
    print("  Mỗi inner split fit lại StandardScaler/PCA6/MinMax trên inner-train.")
    print("  Holdout 63 mẫu KHÔNG được dùng.\n")
    _check_state_backend()

    specs = model_specs(include_optional)
    results, pred_rows, pick_rows = [], [], []
    for spec in specs:
        t0 = time.perf_counter()
        per_seed = []
        for seed in SEEDS:
            folds, picks, rows = _run_clean_model(Xr, yr, spec, seed)
            per_seed.append(float(np.mean(folds)))
            pred_rows.extend(rows)
            pick_rows.extend(picks)
            print(f"  {spec['name']:28s} seed={seed}  "
                  f"{per_seed[-1]:6.2f}  folds={[round(f, 2) for f in folds]}",
                  flush=True)
        results.append(_summary_row(spec["name"], per_seed,
                                    time.perf_counter() - t0))
        # Ghi tăng dần: model bắt buộc đứng trước nên artifact luôn dùng được.
        pd.DataFrame(results).to_csv(CLEAN_RESULTS, index=False)
        pd.DataFrame(pred_rows).to_csv(CLEAN_PREDICTIONS, index=False)
        pd.DataFrame(pick_rows).to_csv(CLEAN_PICKS, index=False)
        print(f"  => {spec['name']:28s} "
              f"{results[-1]['Mean across seeds (%)']:6.2f} "
              f"± {results[-1]['SD across seeds (%)']:4.2f}  "
              f"[{results[-1]['Min (%)']:.2f}, {results[-1]['Max (%)']:.2f}]  "
              f"({results[-1]['Runtime (s)']:.1f}s)\n", flush=True)

    _validate_predictions(pd.DataFrame(pred_rows))
    _write_clean_validation(results)
    print(f"  TASK A runtime: {time.perf_counter() - t_stage:.1f} s")
    print(f"  -> {CLEAN_RESULTS}")
    print(f"  -> {CLEAN_PREDICTIONS}")
    print(f"  -> {CLEAN_PICKS}")


def _write_clean_validation(results):
    """Đối chiếu 4 model trùng protocol với inner_refit_sensitivity.csv.

    Module cũ đó đã chạy đúng protocol refit-inner cho bốn model; nếu hai
    implementation độc lập cho cùng số thì đó là kiểm tra chéo hữu ích.
    """
    ref_path = config.RESULTS_DIR / "inner_refit_sensitivity.csv"
    if not ref_path.exists():
        return
    ref = pd.read_csv(ref_path).set_index("Model")
    rows = []
    for r in results:
        name = r["Model"]
        if name not in ref.index:
            continue
        rows.append({
            "Model": name,
            "inner_refit_sensitivity mean (%)": float(
                ref.loc[name, "Mean across seeds (%)"]),
            "clean_protocol mean (%)": r["Mean across seeds (%)"],
            "Delta (pp)": round(r["Mean across seeds (%)"]
                                - float(ref.loc[name, "Mean across seeds (%)"]), 2),
            "Match": bool(abs(r["Mean across seeds (%)"]
                              - float(ref.loc[name, "Mean across seeds (%)"]))
                          <= 0.011),
        })
    if rows:
        pd.DataFrame(rows).to_csv(CLEAN_VALIDATION, index=False)


def _validate_predictions(df):
    """Mỗi mẫu xuất hiện đúng một lần cho mỗi (model, seed)."""
    n = len(data.make_split(*data.load_raw()).y_train)
    problems = []
    for (model, seed), g in df.groupby(["Model", "Seed"]):
        idx = np.sort(g["Sample index"].values)
        if len(idx) != n or not np.array_equal(idx, np.arange(n)):
            problems.append(f"{model} seed={seed}: {len(idx)} rows, "
                            f"unique={len(np.unique(idx))}")
        per_fold = g.groupby("Fold").size()
        if not (per_fold == n // config.N_SPLITS).all():
            problems.append(f"{model} seed={seed}: fold sizes {per_fold.tolist()}")
    if problems:
        raise RuntimeError("Prediction completeness check failed:\n"
                           + "\n".join(problems))
    print(f"  OK: mỗi mẫu xuất hiện đúng một lần cho mỗi (model, seed); "
          f"{df['Model'].nunique()} model x {df['Seed'].nunique()} seed x {n} mẫu.")


# ------------------------------------------------------------------ TASK B
def _flat_sklearn(X_raw, y, grid, kernel, seed):
    """Flat grid: preprocessing theo fold, chọn config trên chính 5 fold đó."""
    outer = StratifiedKFold(config.N_SPLITS, shuffle=True, random_state=seed)
    prepared = []
    for tr, va in outer.split(X_raw, y):
        prep = Preprocessor().fit(X_raw[tr])
        prepared.append((prep.transform(X_raw[tr]),
                         prep.transform(X_raw[va]), tr, va))
    scores, fold_accs = [], []
    for params in grid:
        accs = []
        for A, B, tr, va in prepared:
            pred = SVC(kernel=kernel, **params).fit(A, y[tr]).predict(B)
            accs.append(accuracy_score(y[va], pred) * 100)
        fold_accs.append(accs)
        scores.append(float(np.mean(accs)))
    best = int(np.argmax(scores))
    return fold_accs[best], float(scores[best]), dict(grid[best])


def _flat_quantum(X_raw, y, c_grid, circuit, seed):
    outer = StratifiedKFold(config.N_SPLITS, shuffle=True, random_state=seed)
    prepared = []
    for tr, va in outer.split(X_raw, y):
        prep = Preprocessor().fit(X_raw[tr])
        A = prep.transform(X_raw[tr])
        B = prep.transform(X_raw[va])
        S_A = _states(A, circuit)
        prepared.append((gram(S_A), gram(S_A, _states(B, circuit)), tr, va))
    scores, fold_accs = [], []
    for c in c_grid:
        accs = []
        for K_tr, K_va, tr, va in prepared:
            pred = SVC(kernel="precomputed", C=c).fit(K_tr, y[tr]).predict(K_va)
            accs.append(accuracy_score(y[va], pred) * 100)
        fold_accs.append(accs)
        scores.append(float(np.mean(accs)))
    best = int(np.argmax(scores))
    return fold_accs[best], float(scores[best]), {"C": float(c_grid[best])}


def _flat_table(long_rows, summary):
    """Ghép per-seed rows và summary rows vào một bảng có cột Row type."""
    rows = []
    for r in long_rows:
        rows.append({
            "Row type": "per-seed", "Model": r["Model"], "Seed": r["Seed"],
            "Mean CV (%)": r["Mean CV (%)"],
            "SD within seed (%)": r["SD within seed (%)"],
            "Selected": r["Selected"],
            "Mean across seeds (%)": "", "SD across seeds (%)": "",
            "Min (%)": "", "Max (%)": "", "Per-seed means": "",
        })
    for r in summary:
        rows.append({
            "Row type": "summary", "Model": r["Model"], "Seed": "",
            "Mean CV (%)": "", "SD within seed (%)": "", "Selected": "",
            "Mean across seeds (%)": r["Mean across seeds (%)"],
            "SD across seeds (%)": r["SD across seeds (%)"],
            "Min (%)": r["Min (%)"], "Max (%)": r["Max (%)"],
            "Per-seed means": r["Per-seed means"],
        })
    return rows


def run_flat_stage():
    """TASK B: flat-grid 10 partition cho năm model bắt buộc."""
    t_stage = time.perf_counter()
    X, y = data.load_raw()
    split = data.make_split(X, y)
    Xr, yr = split.X_train_raw, split.y_train
    print(config.SEP)
    print("  TASK B — FLAT-GRID 10 PARTITIONS (selection bias reference)")
    print(config.SEP)
    print("  Cùng 5 fold: chọn hyperparameter trên chính các fold báo cáo "
          "(không inner CV).\n")
    _check_state_backend()

    specs = [s for s in model_specs(include_optional=False)
             if s["name"] in REQUIRED_MODELS]
    assert len(specs) == len(REQUIRED_MODELS)
    long_rows, summary = [], []
    for spec in specs:
        t0 = time.perf_counter()
        per_seed = []
        for seed in SEEDS:
            if spec["kind"] == "quantum":
                accs, mean, best = _flat_quantum(
                    Xr, yr, [p["C"] for p in spec["grid"]], spec["circuit"], seed)
            else:
                accs, mean, best = _flat_sklearn(
                    Xr, yr, spec["grid"], spec["kernel"], seed)
            per_seed.append(mean)
            long_rows.append({
                "Model": spec["name"], "Seed": int(seed),
                "Mean CV (%)": round(mean, 2),
                "SD within seed (%)": round(float(np.std(accs)), 2),
                "Selected": str(best),
            })
            print(f"  {spec['name']:28s} seed={seed}  {mean:6.2f}  "
                  f"folds={[round(a, 2) for a in accs]}  pick={best}",
                  flush=True)
        summary.append(_summary_row(spec["name"], per_seed,
                                    time.perf_counter() - t0))
        # Một file duy nhất chứa cả per-seed và mean/SD: cột "Row type" phân biệt.
        pd.DataFrame(_flat_table(long_rows, summary)).to_csv(
            FLAT_RESULTS, index=False)
        pd.DataFrame(summary).to_csv(FLAT_SUMMARY, index=False)
        print(f"  => {spec['name']:28s} "
              f"{summary[-1]['Mean across seeds (%)']:6.2f} "
              f"± {summary[-1]['SD across seeds (%)']:4.2f}  "
              f"({summary[-1]['Runtime (s)']:.1f}s)\n", flush=True)

    print(f"  TASK B runtime: {time.perf_counter() - t_stage:.1f} s")
    print(f"  -> {FLAT_RESULTS}")
    print(f"  -> {FLAT_SUMMARY}")


# ------------------------------------------------------------- TASK C / D
def _load_predictions():
    if not CLEAN_PREDICTIONS.exists():
        raise FileNotFoundError(
            f"Thiếu {CLEAN_PREDICTIONS}; chạy --stage clean trước.")
    df = pd.read_csv(CLEAN_PREDICTIONS)
    _validate_predictions(df)
    return df


def _fold_accuracy_table(df):
    """(model, seed, fold) -> accuracy (%), kèm kiểm tra cùng validation set."""
    acc = {}
    sample_sets = {}
    for (model, seed, fold), g in df.groupby(["Model", "Seed", "Fold"]):
        key = (int(seed), int(fold))
        idx = tuple(np.sort(g["Sample index"].values))
        if key in sample_sets and sample_sets[key] != idx:
            raise RuntimeError(f"Validation set khác nhau giữa model ở {key}")
        sample_sets[key] = idx
        acc[(model, int(seed), int(fold))] = float(
            (g["y_true"].values == g["y_pred"].values).mean() * 100)
    return acc


H6_COMPARISONS = [
    ("Quantum (C only)", "RBF C only gamma=1.30", "Quantum vs matched RBF"),
    ("Quantum (C only)", "RBF tuned (C,gamma)", "Quantum vs RBF tuned"),
    ("Quantum (C only)", "Polynomial (d,C,gamma)", "Quantum vs Polynomial"),
    ("Quantum (C only)", "Linear (C)", "Quantum vs Linear"),
    ("Polynomial (d,C,gamma)", "RBF tuned (C,gamma)", "Polynomial vs RBF"),
]


def _holm(pvals):
    """Holm step-down, đơn điệu."""
    p = np.asarray(pvals, dtype=float)
    m = len(p)
    order = np.argsort(p)
    out = np.empty(m)
    running = 0.0
    for rank, i in enumerate(order):
        adj = min(1.0, (m - rank) * p[i])
        running = max(running, adj)
        out[i] = running
    return out


def run_h6(df):
    """TASK C: H6-10p family, corrected resampled t-test trên 50 fold diffs."""
    print(config.SEP)
    print("  TASK C — H6-10p (5 so sánh khai báo trước, 10 partitions)")
    print(config.SEP)
    acc = _fold_accuracy_table(df)
    k = config.N_SPLITS
    r = len(SEEDS)
    n_folds_total = k * r
    # n_test = kích thước outer-validation; n_train = 145 - n_test (outer-train).
    n_test = int(df[(df["Model"] == REQUIRED_MODELS[0])
                    & (df["Seed"] == SEEDS[0])
                    & (df["Fold"] == 0)].shape[0])
    n_all = int(df["Sample index"].max()) + 1
    n_train = n_all - n_test
    assert n_folds_total == 50
    assert n_test * k == n_all

    factor = 1.0 / n_folds_total + n_test / n_train
    df_t = n_folds_total - 1

    raw_p, rows = [], []
    for a, b, label in H6_COMPARISONS:
        diffs = np.array([acc[(a, s, f)] - acc[(b, s, f)]
                          for s in SEEDS for f in range(k)])
        mean_d = float(diffs.mean())
        sd_d = float(diffs.std(ddof=1))
        se_corr = float(np.sqrt(factor * np.var(diffs, ddof=1)))
        t = mean_d / se_corr if se_corr > 1e-12 else (
            0.0 if abs(mean_d) < 1e-12 else np.inf)
        p = float(2 * stats.t.sf(abs(t), df_t)) if np.isfinite(t) else 0.0
        raw_p.append(p)
        rows.append({
            "Comparison": label,
            "Model A": a,
            "Model B": b,
            "Mean diff (pp)": round(mean_d, 4),
            "SD fold diffs (pp)": round(sd_d, 4),
            "Corrected SE (pp)": round(se_corr, 4),
            "t": round(float(t), 4) if np.isfinite(t) else "inf",
            "df": df_t,
            "p raw": round(p, 4),
            "k folds": k,
            "r repeats": r,
            "n_test": n_test,
            "n_train": n_train,
            "Correction factor": round(factor, 4),
        })
        print(f"  {label:28s} {mean_d:+6.2f} pp  SD {sd_d:4.2f}  "
              f"SE* {se_corr:4.2f}  t={t:+6.3f}  p={p:.4f}", flush=True)

    holm = _holm(raw_p)
    note = ("H6-10p confirmatory family (pre-specified, 5 comparisons). "
            "Replaces the one-partition (seed 42) H6 as confirmatory; the old "
            "McNemar/holdout and flat-CV rows become exploratory. Corrected "
            "resampled t-test (Nadeau & Bengio 2003 / Bouckaert & Frank 2004): "
            "SE = sqrt((1/(k*r) + n_test/n_train) * var(fold diffs)), "
            "df = k*r - 1. Fold diffs share samples across partitions; the "
            "correction does not fully model that dependence.")
    for i, row in enumerate(rows):
        row["p Holm (5)"] = round(float(holm[i]), 4)
        row["Note"] = note
    pd.DataFrame(rows).to_csv(H6_RESULTS, index=False)
    print(f"  Holm (5): " + ", ".join(
        f"{rows[i]['Comparison']} p={rows[i]['p Holm (5)']}"
        for i in np.argsort(raw_p)))
    print(f"  -> {H6_RESULTS}")


H11_PAIRS = [
    ("Quantum (C only)", "RBF C only gamma=1.30", "Quantum vs matched RBF"),
    ("Quantum (C only)", "RBF tuned (C,gamma)", "Quantum vs RBF tuned"),
    ("Quantum (C only)", "Polynomial (d,C,gamma)", "Quantum vs Polynomial"),
    ("Quantum (C only)", "Linear (C)", "Quantum vs Linear"),
    ("Polynomial (d,C,gamma)", "RBF tuned (C,gamma)", "Poly vs RBF tuned"),
    ("Ring ZZ 2 reps (C only)", "RBF C only gamma=4.00", "Ring vs RBF gamma=4.00"),
    ("Ring ZZ 2 reps (C only)", "RBF C only gamma=1.30", "Ring vs RBF gamma=1.30"),
    ("Ring ZZ 2 reps (C only)", "RBF C only gamma=2.00", "Ring vs RBF gamma=2.00"),
    ("Quantum (alpha,C)", "RBF C only gamma=1.30", "alpha,C vs matched RBF"),
]


H11_SKIPPED = [
    ("Quantum (C only)", "RBF C only gamma=scale", "Quantum vs RBF gamma=scale",
     "Not computed under the clean protocol: gamma='scale' is computed from the "
     "fold data at fit time, not a fixed bandwidth, and no clean run exists. "
     "The old exploratory value (+3.80 pp, raw p=0.0008, Holm 0.0088 in the old "
     "11-pair H11) must not be cited as confirmatory."),
]


def _per_sample_correctness(df, model, n_samples):
    """(n_seeds, n_samples) correctness, kiểm tra đủ 10 partition x mẫu."""
    sub = df[df["Model"] == model]
    if sub.empty:
        raise KeyError(model)
    C = np.full((len(SEEDS), n_samples), np.nan)
    for si, seed in enumerate(SEEDS):
        g = sub[sub["Seed"] == seed]
        idx = g["Sample index"].values
        if len(idx) != n_samples or len(np.unique(idx)) != n_samples:
            raise RuntimeError(f"{model} seed={seed}: thiếu/mẫu trùng")
        C[si, idx] = (g["y_true"].values == g["y_pred"].values).astype(float)
    if np.isnan(C).any():
        raise RuntimeError(f"{model}: có mẫu chưa được dự đoán out-of-fold")
    return C


def run_h11(df):
    """TASK D: pooled out-of-fold bootstrap trên 145 mẫu (paired)."""
    print(config.SEP)
    print("  TASK D — H11 POOLED OUT-OF-FOLD BOOTSTRAP")
    print(config.SEP)
    n_samples = int(df["Sample index"].max()) + 1
    models = sorted(df["Model"].unique())
    corr = {}
    for model in models:
        C = _per_sample_correctness(df, model, n_samples)
        corr[model] = C.mean(axis=0)      # trung bình qua 10 partition
        print(f"  {model:28s} pooled OOF acc "
              f"{corr[model].mean() * 100:6.2f}%  (n={n_samples})", flush=True)

    rng = np.random.default_rng(BOOTSTRAP_SEED)
    # Cùng một bộ resample cho mọi cặp: paired bootstrap, dễ so sánh.
    boot_idx = rng.integers(0, n_samples, size=(N_BOOT, n_samples))

    note = ("Pooled out-of-fold bootstrap over the 145 training samples, "
            "paired by sample; 10,000 resamples; 2.5/97.5 percentiles. "
            "Correct data-sampling interval for a paired difference; NOT the "
            "one-accuracy 1 SE (+/-3.5 pp) and NOT a t-CI over 10 partition "
            "means (that reflects fold-split noise only).")
    rows = []
    for a, b, label in H11_PAIRS:
        row = {"Comparison": label, "Model A": a, "Model B": b,
               "N samples": n_samples, "N resamples": N_BOOT,
               "Bootstrap seed": BOOTSTRAP_SEED}
        if a not in corr or b not in corr:
            missing = [m for m in (a, b) if m not in corr]
            row.update({
                "Pooled OOF diff (pp)": "",
                "Bootstrap 95% CI low (pp)": "",
                "Bootstrap 95% CI high (pp)": "",
                "Bootstrap SE (pp)": "",
                "Percentile p (two-sided, exploratory)": "",
                "Clean protocol": "not computed",
                "Note": f"Not computed: {missing} chưa chạy dưới clean protocol.",
            })
            rows.append(row)
            continue
        d = corr[a] - corr[b]
        obs = float(d.mean() * 100)
        boot = d[boot_idx].mean(axis=1) * 100
        lo, hi = np.percentile(boot, [2.5, 97.5])
        p = float(min(1.0, 2 * min((boot <= 0).mean(), (boot >= 0).mean())))
        row.update({
            "Pooled OOF diff (pp)": round(obs, 2),
            "Bootstrap 95% CI low (pp)": round(float(lo), 2),
            "Bootstrap 95% CI high (pp)": round(float(hi), 2),
            "Bootstrap SE (pp)": round(float(boot.std(ddof=1)), 2),
            "Percentile p (two-sided, exploratory)": round(p, 4),
            "Clean protocol": "clean nested (preprocessing refit per inner split)",
            "Note": note,
        })
        rows.append(row)
        print(f"  {label:28s} {obs:+6.2f} pp  CI [{lo:+.2f}, {hi:+.2f}]  "
              f"p={p:.4f}", flush=True)

    # Các cặp cũ không chạy được dưới protocol sạch: ghi rõ, không bỏ im lặng.
    for a, b, label, why in H11_SKIPPED:
        rows.append({
            "Comparison": label, "Model A": a, "Model B": b,
            "N samples": n_samples, "N resamples": "", "Bootstrap seed": "",
            "Pooled OOF diff (pp)": "",
            "Bootstrap 95% CI low (pp)": "",
            "Bootstrap 95% CI high (pp)": "",
            "Bootstrap SE (pp)": "",
            "Percentile p (two-sided, exploratory)": "",
            "Clean protocol": "not computed",
            "Note": why,
        })

    pd.DataFrame(rows).to_csv(H11_RESULTS, index=False)
    print(f"  -> {H11_RESULTS}")


def run_post_stage():
    df = _load_predictions()
    run_h6(df)
    run_h11(df)


def main():
    parser = argparse.ArgumentParser(
        description="Clean nested protocol + H6-10p/H11 artifacts.")
    parser.add_argument("--stage", choices=["all", "clean", "flat", "post"],
                        default="all")
    parser.add_argument("--no-optional", action="store_true",
                        help="bỏ Quantum (alpha,C) và Ring ZZ 2 reps")
    args = parser.parse_args()

    t0 = time.perf_counter()
    if args.stage in ("all", "clean"):
        run_clean_stage(include_optional=not args.no_optional)
    if args.stage in ("all", "flat"):
        run_flat_stage()
    if args.stage in ("all", "post"):
        run_post_stage()
    print(config.SEP)
    print(f"  TOTAL runtime: {time.perf_counter() - t0:.1f} s")
    print(config.SEP)


if __name__ == "__main__":
    main()
