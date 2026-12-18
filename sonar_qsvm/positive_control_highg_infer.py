"""A/B/C inference for the selected high-g map (top-3/top-10 targets).

The original ``positive_control_highg`` run stored only mean/SD and partition
bootstrap intervals, not per-sample predictions.  This module re-runs only the
selected map's top-3 and top-10 targets (quantum arm and matched-RBF null arm)
for the two models needed in the paired comparison, stores predictions, and
computes A/B/C exactly as in ``uncertainty_abc``.  The map selection itself is
still label-free and deterministic, so the selected map should be adjacent
alpha=0.50 (g=3.078 at lambda=1e-3).

Outputs:
  results/positive_control_highg_selected_predictions.csv
  results/positive_control_highg_selected_abc.csv
  results/positive_control_highg_selected_master.csv
"""
import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import rbf_kernel
from sklearn.model_selection import StratifiedKFold

from . import config, data
from .positive_control_highg import (CANDIDATES, MODEL_Q, MODEL_R,
                                     MODE_FIXED, MODE_P2, SEEDS,
                                     _check_fast_states, _run_fixed_fold,
                                     _run_p2_fold, build_targets,
                                     evaluate_map, select_map)
from .uncertainty_abc import compare_frames, _original_row_map

PRED_PATH = config.RESULTS_DIR / "positive_control_highg_selected_predictions.csv"
ABC_PATH = config.RESULTS_DIR / "positive_control_highg_selected_abc.csv"
MASTER_PATH = config.RESULTS_DIR / "positive_control_highg_selected_master.csv"
ORIG_PATH = config.RESULTS_DIR / "positive_control_highg.csv"


def _parse_ms(s):
    return float(str(s).split("+/-")[0].strip())


def main():
    X, y = data.load_raw()
    split = data.make_split(X, y)
    Xr = split.X_train_raw
    _check_fast_states()

    print("Re-evaluating candidate maps to select the high-g map...")
    map_rows = [evaluate_map(spec, Xr) for spec in CANDIDATES]
    selected, reason, _ = select_map(map_rows)
    print(f"selected: {selected['spec'].name}; {reason}")
    cond = {
        "key": "selected", "spec": selected["spec"],
        "alpha": selected["spec"].alpha, "gamma": selected["gamma"],
        "K": selected["K"], "A": selected["A"],
        "K_rbf": rbf_kernel(selected["A"], gamma=selected["gamma"]),
        "label": f"selected map: {selected['spec'].name}",
    }
    targets = build_targets([cond], include_secondary=False)
    print("targets:", [t["name"] for t in targets])

    rows = []
    for target in targets:
        y_t = target["y"]
        for mode in (MODE_FIXED, MODE_P2):
            for model in (MODEL_Q, MODEL_R):
                for seed in SEEDS:
                    outer = StratifiedKFold(config.N_SPLITS, shuffle=True,
                                            random_state=seed)
                    for fold, (tr, va) in enumerate(
                            outer.split(np.zeros((len(y_t), 1)), y_t)):
                        if mode == MODE_FIXED:
                            acc, pred, best = _run_fixed_fold(
                                cond["K"], cond["A"], y_t, tr, va, model,
                                cond["gamma"])
                        else:
                            acc, pred, best = _run_p2_fold(
                                Xr, y_t, tr, va, model, cond["spec"],
                                cond["alpha"], cond["gamma"])
                        for i, idx in enumerate(va):
                            rows.append({
                                "Target": target["name"], "Mode": mode,
                                "Model": model, "Seed": int(seed),
                                "Fold": int(fold),
                                "Sample index": int(idx),
                                "y_true": int(y_t[idx]),
                                "y_pred": int(pred[i]),
                                "Correct": int(int(pred[i]) == int(y_t[idx])),
                            })
                print(f"{target['name']:48s} {mode:10s} {model:18s} done",
                      flush=True)

    pdf = pd.DataFrame(rows)
    pdf.to_csv(PRED_PATH, index=False)

    # Reproduce the stored means for the selected map.
    orig = pd.read_csv(ORIG_PATH)
    orig = orig[orig["Map"].str.contains("selected map", na=False)]
    for target in targets:
        for mode in (MODE_FIXED, MODE_P2):
            for model, col in ((MODEL_Q, "QSVM"), (MODEL_R, "matched RBF")):
                g = pdf[(pdf.Target == target["name"]) & (pdf.Mode == mode)
                        & (pdf.Model == model)]
                seed_means = []
                for seed in SEEDS:
                    gg = g[g.Seed == seed]
                    fold_acc = gg.groupby("Fold")["Correct"].mean() * 100.0
                    seed_means.append(float(fold_acc.mean()))
                got = float(np.mean(seed_means))
                hit = orig[(orig.Target == target["name"])
                           & (orig.Mode == mode)]
                if len(hit) != 1:
                    raise RuntimeError(f"stored row missing {target['name']} {mode}")
                exp = _parse_ms(hit.iloc[0][col])
                if abs(got - exp) > 0.03:
                    raise RuntimeError(
                        f"mean mismatch {target['name']} {mode} {model}: "
                        f"{got:.3f} vs {exp:.3f}")

    orig_idx, _ = _original_row_map()
    abc_rows = []
    idx = {}
    for target in targets:
        for mode in (MODE_FIXED, MODE_P2):
            sub = pdf[(pdf.Target == target["name"]) & (pdf.Mode == mode)
                      & (pdf.Model.isin([MODEL_Q, MODEL_R]))].copy()
            res = compare_frames(sub, MODEL_Q, sub, MODEL_R, orig_idx)
            q = sub[sub.Model == MODEL_Q]
            r = sub[sub.Model == MODEL_R]
            row = {
                "Target": target["name"], "Mode": mode,
                "QSVM": round(float((q.y_true == q.y_pred).mean() * 100), 2),
                "Matched RBF": round(float((r.y_true == r.y_pred).mean() * 100), 2),
                "Delta": round(res["A mean diff"], 4),
                "A SE": round(res["A SE"], 4),
                "A p": round(res["A p"], 4),
                "B CI low": round(res["B CI low"], 4),
                "B CI high": round(res["B CI high"], 4),
                "C CI low": round(res["C CI low"], 4),
                "C CI high": round(res["C CI high"], 4),
            }
            abc_rows.append(row)
            idx[(target["name"], mode)] = row
            print(f"{target['name']:48s} {mode:10s} d={row['Delta']:+5.2f} "
                  f"A p={row['A p']:.4f} B=[{row['B CI low']:+.2f},{row['B CI high']:+.2f}] "
                  f"C=[{row['C CI low']:+.2f},{row['C CI high']:+.2f}]")
    adf = pd.DataFrame(abc_rows)
    adf.to_csv(ABC_PATH, index=False)

    master = []
    for k in (3, 10):
        q_name = f"top{k} [selected map labels]"
        r_name = f"top{k} [selected matched-RBF labels]"
        for mode in (MODE_FIXED, MODE_P2):
            q = idx[(q_name, mode)]
            n = idx[(r_name, mode)]
            q_pass = bool(q["A p"] < 0.05 and q["Delta"] > 0)
            n_pass = bool(n["A p"] < 0.05 and n["Delta"] < 0)
            master.append({
                "Pair": f"high-g top-{k}", "Mode": mode,
                "Q delta": q["Delta"], "Q A p": q["A p"],
                "Q B CI low": q["B CI low"], "Q B CI high": q["B CI high"],
                "Q C CI low": q["C CI low"], "Q C CI high": q["C CI high"],
                "Null delta": n["Delta"], "Null A p": n["A p"],
                "Null B CI low": n["B CI low"], "Null B CI high": n["B CI high"],
                "Null C CI low": n["C CI low"], "Null C CI high": n["C CI high"],
                "Q arm pass (A)": "yes" if q_pass else "no",
                "Null arm pass (A)": "yes" if n_pass else "no",
                "PASS (A only)": "yes" if (q_pass and n_pass) else "no",
            })
    mdf = pd.DataFrame(master)
    mdf.to_csv(MASTER_PATH, index=False)
    print(mdf[["Pair", "Mode", "Q delta", "Q A p",
               "Null delta", "Null A p", "PASS (A only)"]].to_string(index=False))
    print(f"wrote {PRED_PATH}, {ABC_PATH}, {MASTER_PATH}")


if __name__ == "__main__":
    main()
