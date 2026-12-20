"""Blocked outer CV (K=5, offsets 0-4): blocked inner selection vs random inner.

Reviewer issue. ``blocked_k5_results.csv`` scores blocked outer folds with
hyperparameters chosen by a RANDOM stratified inner 5-fold (seed 7).  A random
inner CV rewards configurations that interpolate well inside the training
blocks, so the report's finding "Linear is robust under blocked CV while the
non-linear kernels collapse" could partly be an artefact of how C / gamma were
chosen rather than of the kernels themselves.

Variants (identical 25 outer folds for all of them):
  R   random stratified inner 5-fold, seed 7 -- control; must reproduce
      blocked_k5_predictions.csv
  A1  inner 5-fold made of CONTIGUOUS blocks of the outer-train (per class,
      sorted by original row order, cut into 5) -- treatment
  A2  leave-one-block-out: the other 4 outer blocks act as inner folds
Everything else is the protocol of clean_protocol: preprocessing refit on each
inner-train, first-max tie-breaking, refit on the outer-train, score the blocked
outer-validation block.

Task 2 re-analyses the EXISTING blocked K=5 predictions under different degrees
of freedom, because the 25 fold differences come from 5 offsets that share the
same 145 samples.

Run:   python -m sonar_qsvm.blocked_inner_cv
Out:   results/blocked_inner_cv_results.csv
       results/blocked_inner_cv_predictions.csv
       results/blocked_inner_cv_picks.csv
       results/blocked_inner_cv_summary.csv
       results/blocked_inner_cv_inference.csv
       results/blocked_k5_df_sensitivity.csv
"""

import time

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import accuracy_score
from sklearn.svm import SVC

from . import config, data
from .blocked_repeated import _original_train_order, _validate_folds, blocked_folds
from .clean_protocol import (MATCHED_GAMMA, _c_grid, _inner_folds,
                             _rbf_fixed_grid, _score_quantum, _score_sklearn,
                             _states, feature_map)
from .models import linear_grid, poly_grid, rbf_grid
from .preprocessing import Preprocessor
from .quantum_kernel import gram

R = config.RESULTS_DIR
K = 5
OFFSETS = [0, 1, 2, 3, 4]
N_TEST, N_TRAIN = 29, 116

MODELS = [
    ("Quantum (C only)", "quantum"),
    ("RBF C only gamma=1.30", "rbf_matched"),
    ("RBF tuned (C,gamma)", "rbf_tuned"),
    ("Polynomial (d,C,gamma)", "poly"),
    ("Linear (C)", "linear"),
]
KERNEL = {"rbf_matched": "rbf", "rbf_tuned": "rbf", "poly": "poly",
          "linear": "linear"}

PAIRS = [
    ("Quantum (C only)", "RBF C only gamma=1.30", "Quantum vs matched RBF"),
    ("Quantum (C only)", "RBF tuned (C,gamma)", "Quantum vs RBF tuned"),
    ("Quantum (C only)", "Polynomial (d,C,gamma)", "Quantum vs Polynomial"),
    ("Quantum (C only)", "Linear (C)", "Quantum vs Linear"),
    ("Polynomial (d,C,gamma)", "RBF tuned (C,gamma)", "Polynomial vs RBF tuned"),
]
HOLM_FAMILY = ["Quantum vs matched RBF", "Quantum vs RBF tuned",
               "Quantum vs Polynomial", "Quantum vs Linear"]


def _grid(kind):
    return {
        "quantum": _c_grid(),
        "rbf_matched": _rbf_fixed_grid(MATCHED_GAMMA),
        "rbf_tuned": rbf_grid(),
        "poly": poly_grid(),
        "linear": linear_grid(),
    }[kind]


# ---------------------------------------------------------------- inner folds
def _class_blocks(y, orig_index, n_splits, offset):
    """Per class: positions sorted by row order, rotated by offset, cut."""
    out = []
    for cls in np.unique(y):
        pos = np.flatnonzero(y == cls)
        pos = pos[np.argsort(orig_index[pos], kind="stable")]
        pos = np.roll(pos, -int(offset))
        out.append(np.array_split(pos, n_splits))
    return out


def inner_folds(variant, tr, y, orig_index, offset, outer_k):
    """Inner folds of one outer-training set as (itr, iva) full-set indices."""
    y_tr = y[tr]
    if variant == "R":
        return [(tr[itr], tr[iva]) for itr, iva in _inner_folds(y_tr)]
    if variant == "A1":
        blocks = []
        for cls in np.unique(y_tr):
            pos = tr[y_tr == cls]
            pos = pos[np.argsort(orig_index[pos], kind="stable")]
            blocks.append(np.array_split(pos, K))
        folds = []
        for k in range(K):
            iva = np.sort(np.concatenate([b[k] for b in blocks]))
            folds.append((np.setdiff1d(tr, iva), iva))
        return folds
    if variant == "A2":
        blocks = _class_blocks(y, orig_index, K, offset)
        folds = []
        for j in range(K):
            if j == outer_k:
                continue
            iva = np.sort(np.concatenate([b[j] for b in blocks]))
            folds.append((np.setdiff1d(tr, iva), iva))
        return folds
    raise ValueError(variant)


# ---------------------------------------------------------------- selection
def _select(kind, X_raw, y, folds):
    """First-max tie-breaking; preprocessing refit on every inner-train."""
    grid = _grid(kind)
    prepared = []
    for itr, iva in folds:
        assert not np.intersect1d(itr, iva).size
        prep = Preprocessor().fit(X_raw[itr])
        A = prep.transform(X_raw[itr])
        B = prep.transform(X_raw[iva])
        if kind == "quantum":
            S_A = _states(A, feature_map)
            prepared.append((gram(S_A), gram(S_A, _states(B, feature_map)),
                             itr, iva))
        else:
            prepared.append((A, B, itr, iva))
    scores = np.zeros(len(grid))
    for j, params in enumerate(grid):
        for A, B, itr, iva in prepared:
            if kind == "quantum":
                pred = SVC(kernel="precomputed", C=params["C"]).fit(
                    A, y[itr]).predict(B)
            else:
                pred = SVC(kernel=KERNEL[kind], **params).fit(
                    A, y[itr]).predict(B)
            scores[j] += accuracy_score(y[iva], pred)
    best = int(np.argmax(scores))
    return dict(grid[best]), float(scores[best] / len(folds))


def run_variant(variant, Xr, yr, orig):
    t0 = time.perf_counter()
    rows, picks, preds = [], [], []
    for name, kind in MODELS:
        for offset in OFFSETS:
            folds = blocked_folds(yr, orig, K, offset)
            _validate_folds(folds, yr, f"{variant}: K={K} offset={offset}")
            for k, (tr, va) in enumerate(folds):
                inner = inner_folds(variant, tr, yr, orig, offset, k)
                params, inner_acc = _select(kind, Xr, yr, inner)
                if kind == "quantum":
                    acc, pred = _score_quantum(Xr, yr, tr, va, params,
                                               feature_map)
                else:
                    acc, pred = _score_sklearn(Xr, yr, tr, va, params,
                                               KERNEL[kind])
                rows.append({"Variant": variant, "Model": name, "Offset": offset,
                             "Fold": k, "Acc (%)": round(float(acc), 4),
                             "N inner folds": len(inner)})
                picks.append({"Variant": variant, "Model": name, "Offset": offset,
                              "Fold": k, "Selected": str(params),
                              "Inner val mean (%)": round(inner_acc * 100, 2)})
                for i, idx in enumerate(va):
                    preds.append({"Variant": variant, "Model": name,
                                  "Offset": offset, "Fold": k,
                                  "Sample index": int(idx),
                                  "y_true": int(yr[idx]), "y_pred": int(pred[i]),
                                  "Correct": int(pred[i] == yr[idx])})
        done = pd.DataFrame(rows)
        sub = done[(done["Variant"] == variant) & (done["Model"] == name)]
        print(f"  [{variant}] {name:26s} mean {sub['Acc (%)'].mean():6.2f} "
              f"sd {sub['Acc (%)'].std(ddof=0):5.2f}", flush=True)
    out = (pd.DataFrame(rows), pd.DataFrame(picks), pd.DataFrame(preds))
    print(f"  [{variant}] xong trong {time.perf_counter() - t0:.1f} s", flush=True)
    return out


# ---------------------------------------------------------------- statistics
def corrected_t(diffs, n_units, df, n_test=N_TEST, n_train=N_TRAIN):
    """Nadeau-Bengio corrected resampled t with factor 1/n_units + n_test/n_train."""
    d = np.asarray(diffs, dtype=float)
    factor = 1.0 / n_units + n_test / n_train
    se = float(np.sqrt(factor * np.var(d, ddof=1)))
    m = float(d.mean())
    t = m / se if se > 1e-12 else 0.0
    p = float(2 * stats.t.sf(abs(t), df))
    tcrit = float(stats.t.ppf(0.975, df))
    mde = float((tcrit + stats.t.ppf(0.80, df)) * se)
    return {"Mean diff": m, "SE": se, "t": t, "df": df, "p raw": p,
            "CI low": m - tcrit * se, "CI high": m + tcrit * se,
            "Correction factor": factor, "MDE80": mde}


def holm(pvals):
    p = np.asarray(pvals, dtype=float)
    order = np.argsort(p)
    out = np.empty(len(p))
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(p) - rank) * p[i]))
        out[i] = running
    return out


def fold_acc_table(pred_df, variant):
    """(model, offset, fold) -> accuracy (%)."""
    out = {}
    for (m, o, f), g in pred_df[pred_df["Variant"] == variant].groupby(
            ["Model", "Offset", "Fold"]):
        out[(m, int(o), int(f))] = float(g["Correct"].mean() * 100)
    return out


def pairwise(acc_a, acc_b):
    return np.array([acc_a[(o, f)] - acc_b[(o, f)]
                     for o in OFFSETS for f in range(K)])


def infer(acc, variant, label):
    """acc: {(model, offset, fold): acc}. Rows for every pair of PAIRS."""
    res = {}
    for a, b, name in PAIRS:
        A = {(o, f): acc[(a, o, f)] for o in OFFSETS for f in range(K)}
        B = {(o, f): acc[(b, o, f)] for o in OFFSETS for f in range(K)}
        d = pairwise(A, B)
        r = corrected_t(d, K * len(OFFSETS), K * len(OFFSETS) - 1)
        r["Per-offset means"] = str([round(float(d[o * K:(o + 1) * K].mean()), 2)
                                     for o in range(len(OFFSETS))])
        r["Offsets with diff < 0"] = int(sum(d[o * K:(o + 1) * K].mean() < 0
                                             for o in range(len(OFFSETS))))
        res[name] = r
    ps = [res[n]["p raw"] for n in HOLM_FAMILY]
    hs = holm(ps)
    for n, h in zip(HOLM_FAMILY, hs):
        res[n]["p Holm (4)"] = float(h)
    rows = []
    for a, b, name in PAIRS:
        rows.append({"Variant": label, "Comparison": name, "Model A": a,
                     "Model B": b,
                     **{k: (round(v, 4) if isinstance(v, float) else v)
                        for k, v in res[name].items()}})
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ summaries
def summarize(pred_df):
    rows = []
    for (variant, m), g in pred_df.groupby(["Variant", "Model"]):
        fa = g.groupby(["Offset", "Fold"])["Correct"].mean() * 100
        rows.append({"Variant": variant, "Model": m, "N folds": len(fa),
                     "Mean (%)": round(float(fa.mean()), 2),
                     "SD (%)": round(float(fa.std(ddof=0)), 2),
                     "Min (%)": round(float(fa.min()), 2),
                     "Max (%)": round(float(fa.max()), 2),
                     "Per-offset means (%)": str([round(float(v), 2) for v in
                                                 fa.groupby(level=0).mean()])})
    return pd.DataFrame(rows)


def validate_control(res_r):
    """Variant R must reproduce blocked_k5_predictions.csv fold by fold."""
    old = pd.read_csv(R / "blocked_k5_predictions.csv")
    ref = {(m, int(o), int(f)): float(g["Correct"].mean() * 100)
           for (m, o, f), g in old.groupby(["Model", "Offset", "Fold"])}
    diffs = [abs(res_r[k] - ref[k]) for k in res_r]
    missing = [k for k in ref if k not in res_r]
    print(f"  Kiểm chứng R vs blocked_k5_predictions.csv: {len(diffs)} fold, "
          f"max|diff| = {max(diffs):.2e}, thiếu {len(missing)}", flush=True)
    if diffs and max(diffs) > 0.01 or missing:
        raise RuntimeError("Variant R không tái tạo được kết quả blocked K=5")
    return float(max(diffs))


# -------------------------------------------------------------------- task 2
def df_sensitivity():
    old = pd.read_csv(R / "blocked_k5_predictions.csv")
    acc = {(m, int(o), int(f)): float(g["Correct"].mean() * 100)
           for (m, o, f), g in old.groupby(["Model", "Offset", "Fold"])}
    corr = {(m, int(o)): g.sort_values("Sample index")["Correct"].values
            for (m, o), g in old.groupby(["Model", "Offset"])}
    rng = np.random.default_rng(20261219)
    N_PERM = 100_000
    rows = []

    def add(analysis, name, pair, offset, n_units, r, note, holm_p=None):
        rows.append({"Analysis": analysis, "Comparison": name,
                     "Model A": pair[0], "Model B": pair[1],
                     "Offset": offset, "N units": n_units,
                     **{k: (round(v, 4) if isinstance(v, float) else v)
                        for k, v in r.items()},
                     "p Holm (4)": (round(holm_p, 4) if holm_p is not None else ""),
                     "Note": note})

    for analysis in ("a", "b", "c", "d", "e"):
        holm_ps = None
        if analysis in ("b", "c"):
            fam = []
            for a, b, name in PAIRS[:4]:
                d25 = pairwise({(o, f): acc[(a, o, f)] for o in OFFSETS for f in range(K)},
                               {(o, f): acc[(b, o, f)] for o in OFFSETS for f in range(K)})
                if analysis == "b":
                    fam.append(corrected_t(d25, 25, 4)["p raw"])
                else:
                    d5 = d25.reshape(5, K).mean(axis=1)
                    fam.append(corrected_t(d5, 5, 4)["p raw"])
            holm_ps = dict(zip([p[2] for p in PAIRS[:4]], holm(fam)))
        for a, b, name in PAIRS:
            A = {(o, f): acc[(a, o, f)] for o in OFFSETS for f in range(K)}
            B = {(o, f): acc[(b, o, f)] for o in OFFSETS for f in range(K)}
            d25 = pairwise(A, B)
            d5 = d25.reshape(5, K).mean(axis=1)
            if analysis == "a":
                add("a", name, (a, b), "all", 25, corrected_t(d25, 25, 24),
                    "25 hiệu fold, hệ số 1/25 + 29/116, df=24 (phân tích chính)")
            elif analysis == "b":
                r = corrected_t(d25, 25, 4)
                add("b", name, (a, b), "all", 25, r,
                    "cùng 25 hiệu và cùng SE nhưng df=4 (bảo thủ nhất về bậc tự do)",
                    holm_ps.get(name))
            elif analysis == "c":
                r = corrected_t(d5, 5, 4)
                add("c", name, (a, b), "all", 5, r,
                    "5 hiệu trung bình theo offset, hệ số 1/5 + 29/116, df=4",
                    holm_ps.get(name))
            elif analysis == "d":
                n_neg = int((d5 < 0).sum())
                k = min(n_neg, 5 - n_neg)
                p = min(1.0, 2 * stats.binom.cdf(k, 5, 0.5))
                rows.append({"Analysis": "d", "Comparison": name,
                             "Model A": a, "Model B": b, "Offset": "all",
                             "N units": 5, "Mean diff": round(float(d5.mean()), 4),
                             "SE": "", "t": "", "df": "", "p raw": round(float(p), 4),
                             "CI low": round(float(d5.min()), 4),
                             "CI high": round(float(d5.max()), 4),
                             "Correction factor": "", "MDE80": "",
                             "Offsets with diff < 0": n_neg, "p Holm (4)": "",
                             "Note": "sign test hai phía trên 5 offset; CI low/high "
                                     "ở đây là hiệu nhỏ nhất/lớn nhất theo offset"})
            elif analysis == "e":
                for o in OFFSETS + ["all"]:
                    if o == "all":
                        D = np.mean([corr[(a, oo)] - corr[(b, oo)] for oo in OFFSETS],
                                    axis=0)
                    else:
                        D = corr[(a, o)] - corr[(b, o)]
                    obs = float(D.mean() * 100)
                    signs = rng.choice([-1.0, 1.0], size=(N_PERM, len(D)))
                    perm = (signs @ D) / len(D) * 100
                    p = float((np.abs(perm) >= abs(obs)).mean())
                    rows.append({"Analysis": "e", "Comparison": name,
                                 "Model A": a, "Model B": b, "Offset": o,
                                 "N units": len(D),
                                 "Mean diff": round(obs, 4),
                                 "SE": round(float(D.std(ddof=1) / np.sqrt(len(D)) * 100), 4),
                                 "t": "", "df": "",
                                 "p raw": round(p, 5), "CI low": "", "CI high": "",
                                 "Correction factor": "", "MDE80": "",
                                 "Offsets with diff < 0": "",
                                 "p Holm (4)": "",
                                 "Note": f"paired sign-flip permutation trên "
                                         f"{len(D)} mẫu, {N_PERM} lần (seed 20261219)"})
    out = pd.DataFrame(rows)
    order = {"a": 0, "b": 1, "c": 2, "d": 3, "e": 4}
    return out.iloc[sorted(range(len(out)), key=lambda i: (order[out['Analysis'].iloc[i]],
                                                           PAIRS_NAME.index(out['Comparison'].iloc[i]),
                                                           str(out['Offset'].iloc[i])))]


PAIRS_NAME = [p[2] for p in PAIRS]


def main():
    print(config.SEP)
    print("  BLOCKED K=5: INNER CV THEO KHỐI (A1, A2) SO VỚI INNER NGẪU NHIÊN (R)")
    print(config.SEP)
    X, y = data.load_raw()
    split = data.make_split(X, y)
    Xr, yr = split.X_train_raw, split.y_train
    orig = _original_train_order(X, y, split)
    print(f"  {len(yr)} mẫu train; K={K}, offset {OFFSETS}; outer fold giữ nguyên "
          f"như blocked_repeated.blocked_folds")

    all_rows, all_picks, all_preds = [], [], []
    for variant in ("R", "A1", "A2"):
        rows, picks, preds = run_variant(variant, Xr, yr, orig)
        all_rows.append(rows); all_picks.append(picks); all_preds.append(preds)
        pd.concat(all_preds).to_csv(R / "blocked_inner_cv_predictions.csv", index=False)
        pd.concat(all_rows).to_csv(R / "blocked_inner_cv_results.csv", index=False)
        pd.concat(all_picks).to_csv(R / "blocked_inner_cv_picks.csv", index=False)
        if variant == "R":
            acc_r = fold_acc_table(preds, "R")
            acc_r = {(m, o, f): v for (m, o, f), v in acc_r.items()}
            validate_control({(m, o, f): acc_r[(m, o, f)] for m in MODELS_NAME
                              for o in OFFSETS for f in range(K)})
    res = pd.concat(all_rows, ignore_index=True)
    picks = pd.concat(all_picks, ignore_index=True)
    preds = pd.concat(all_preds, ignore_index=True)
    res.to_csv(R / "blocked_inner_cv_results.csv", index=False)
    picks.to_csv(R / "blocked_inner_cv_picks.csv", index=False)
    preds.to_csv(R / "blocked_inner_cv_predictions.csv", index=False)
    summ = summarize(preds)
    summ.to_csv(R / "blocked_inner_cv_summary.csv", index=False)
    print("\n  Tóm tắt (25 outer fold):")
    print(summ.to_string(index=False))

    # ---------- inference per variant
    inf = []
    accs = {}
    for variant in ("R", "A1", "A2"):
        accs[variant] = {(m, o, f): v for (m, o, f), v in
                         fold_acc_table(preds, variant).items()}
        inf.append(infer(accs[variant], variant, variant))
    # A1 - R và A2 - R: hiệu theo từng fold cho từng mô hình và từng cặp
    for variant in ("A1", "A2"):
        for m, _ in MODELS:
            d = np.array([accs[variant][(m, o, f)] - accs["R"][(m, o, f)]
                          for o in OFFSETS for f in range(K)])
            r = corrected_t(d, 25, 24)
            inf.append(pd.DataFrame([{**{"Variant": f"{variant} − R",
                                         "Comparison": f"{m}: {variant} minus R",
                                         "Model A": m, "Model B": m},
                                     **{k: (round(v, 4) if isinstance(v, float) else v)
                                        for k, v in r.items()},
                                     "Per-offset means": str([round(float(v), 2)
                                                              for v in d.reshape(5, K).mean(axis=1)]),
                                     "Offsets with diff < 0": int((d.reshape(5, K).mean(axis=1) < 0).sum()),
                                     "p Holm (4)": ""}]))
        for a, b, name in PAIRS:
            # d = (A − B)_variant − (A − B)_R, theo từng fold
            d = np.array([(accs[variant][(a, o, f)] - accs[variant][(b, o, f)])
                          - (accs["R"][(a, o, f)] - accs["R"][(b, o, f)])
                          for o in OFFSETS for f in range(K)])
            r = corrected_t(d, 25, 24)
            inf.append(pd.DataFrame([{**{"Variant": f"{variant} − R",
                                         "Comparison": f"{name}: ({variant} diff) minus (R diff)",
                                         "Model A": a, "Model B": b},
                                     **{k: (round(v, 4) if isinstance(v, float) else v)
                                        for k, v in r.items()},
                                     "Per-offset means": "", "Offsets with diff < 0": "",
                                     "p Holm (4)": ""}]))
    inf = pd.concat(inf, ignore_index=True)
    inf.to_csv(R / "blocked_inner_cv_inference.csv", index=False)
    print("\n  Suy luận theo biến thể:")
    print(inf[["Variant", "Comparison", "Mean diff", "SE", "t", "p raw",
               "p Holm (4)", "CI low", "CI high", "Per-offset means"]].to_string(index=False))

    # ---------- task 2
    sens = df_sensitivity()
    sens.to_csv(R / "blocked_k5_df_sensitivity.csv", index=False)
    print("\n  Độ nhạy bậc tự do của kết quả blocked K=5 hiện có:")
    cols = ["Analysis", "Comparison", "Offset", "Mean diff", "SE", "t", "df",
            "p raw", "p Holm (4)", "CI low", "CI high", "MDE80", "Offsets with diff < 0"]
    print(sens[cols].to_string(index=False))
    print(config.SEP)


MODELS_NAME = [m for m, _ in MODELS]

if __name__ == "__main__":
    main()
