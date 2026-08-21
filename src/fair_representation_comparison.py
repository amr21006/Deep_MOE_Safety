from __future__ import annotations
from paths import get_data_path, get_results_path
"""
Fair narrow-versus-wide representation comparison.

Earlier draft tables compared a D=44 benchmark using Youden-J thresholds and one
set of model hyperparameters with a D=236 benchmark using validation-F1 thresholds
and another set.  Such a table cannot isolate representation.  This script fits
the *same* 13 conventional classifiers in both spaces and applies the same
validation-F1 threshold rule.  It also runs the selected v2 Deep MoE with exactly
the same 26-token architecture and parameter count in both spaces: the narrow
32-dimensional word-SVD channel is placed in the first word slots and all extra
word/character slots are zero padded.

Outcome-code fields are excluded and outcome terms are masked in both spaces.
The 2024--2025 test cases are identical and paired McNemar tests compare each
model's narrow and wide predictions.

Output: Codes/verified_fair_representation_results.json
"""

import json
import os
import sys

import numpy as np
import torch
import torch.nn as nn
from catboost import CatBoostClassifier
from lightgbm import LGBMClassifier
from sklearn.ensemble import (
    AdaBoostClassifier,
    ExtraTreesClassifier,
    GradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from statsmodels.stats.contingency_tables import mcnemar
from torch.utils.data import DataLoader, TensorDataset
from xgboost import XGBClassifier

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import deepmoe_v2 as V
import rerun_leakage_audit as R

OUT = get_results_path("verified_fair_representation_results.json")
PRIMARY = json.load(open(get_results_path("verified_v2_results.json"), encoding="utf-8"))
CFG = PRIMARY["selected_config"]
SEEDS = [42, 101, 2024, 7, 123]
EPOCHS = 45
YTR, YV, YTE = R.y_tr, R.y_v, R.y_te


def baseline_factory():
    """Identical hyperparameters to the wide primary benchmark."""
    return {
        "CatBoost": CatBoostClassifier(
            iterations=600, depth=7, learning_rate=0.05, verbose=False,
            random_seed=42, thread_count=6,
        ),
        "LightGBM": LGBMClassifier(
            n_estimators=600, learning_rate=0.05, random_state=42, verbose=-1,
        ),
        "XGBoost": XGBClassifier(
            n_estimators=600, learning_rate=0.05, eval_metric="logloss", random_state=42,
        ),
        "Gradient Boosting": GradientBoostingClassifier(n_estimators=300, random_state=42),
        "Extra Trees": ExtraTreesClassifier(n_estimators=500, random_state=42, n_jobs=6),
        "Random Forest": RandomForestClassifier(n_estimators=500, random_state=42, n_jobs=6),
        "AdaBoost": AdaBoostClassifier(n_estimators=300, random_state=42),
        "SVM (RBF)": SVC(kernel="rbf", probability=True, random_state=42),
        "Logistic Regression": LogisticRegression(max_iter=3000, random_state=42),
        "MLP (tuned)": MLPClassifier(
            hidden_layer_sizes=(256, 128), alpha=1e-4, learning_rate_init=1e-3,
            max_iter=400, early_stopping=True, random_state=42,
        ),
        "K-Nearest Neighbors": KNeighborsClassifier(n_neighbors=7, n_jobs=6),
        "Naive Bayes": GaussianNB(),
        "Decision Tree": DecisionTreeClassifier(random_state=42),
    }


def paired(a_pred, b_pred):
    a_ok, b_ok = a_pred == YTE, b_pred == YTE
    table = [
        [int(np.sum(a_ok & b_ok)), int(np.sum(a_ok & ~b_ok))],
        [int(np.sum(~a_ok & b_ok)), int(np.sum(~a_ok & ~b_ok))],
    ]
    r = mcnemar(table, exact=False, correction=True)
    return {"table": table, "chi2": float(r.statistic), "p_value": float(r.pvalue),
            "significant_at_0.05": bool(r.pvalue < 0.05)}


def padded_narrow_space():
    xtr, xv, xte, d = R.make_space(False, "masked")
    if d != 44:
        raise RuntimeError("expected D=44 narrow space, got %d" % d)

    def pad(x):
        # [12 structured][32 word SVD][128 unused word slots][64 unused char slots]
        return np.hstack([x[:, :12], x[:, 12:44],
                          np.zeros((len(x), 128), dtype=x.dtype),
                          np.zeros((len(x), 64), dtype=x.dtype)])

    return pad(xtr), pad(xv), pad(xte)


def train_deep(xtr, xv, xte, seed):
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    V.USE_ATTENTION = True
    model = V.DeepMoEv2(
        V.SPANS, d_model=CFG["d_model"], heads=CFG["heads"],
        num_experts=CFG["K"], hidden=CFG["hidden"],
        temperature=CFG["tau"], dropout=CFG["dropout"],
    ).to(V.DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=CFG["lr"], weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS)
    loss_fn = V.FocalLoss(CFG["alpha"], CFG["gamma"])
    loader = DataLoader(
        TensorDataset(torch.tensor(xtr, dtype=torch.float32),
                      torch.tensor(YTR, dtype=torch.float32)),
        batch_size=256, shuffle=True, drop_last=True,
        pin_memory=(V.DEVICE.type == "cuda"),
    )
    tv = torch.tensor(xv, dtype=torch.float32).to(V.DEVICE)
    tt = torch.tensor(xte, dtype=torch.float32).to(V.DEVICE)
    best_ap = -1.0
    best_pv = best_pt = None
    from sklearn.metrics import average_precision_score
    for _ in range(EPOCHS):
        model.train()
        for bx, by in loader:
            bx, by = bx.to(V.DEVICE), by.to(V.DEVICE)
            opt.zero_grad()
            p, gate = model(bx)
            loss = loss_fn(p, by) + CFG["lb"] * V.load_balance(gate)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        sched.step()
        model.eval()
        with torch.no_grad():
            pv = model(tv)[0].cpu().numpy()
        ap = average_precision_score(YV, pv)
        if ap > best_ap:
            with torch.no_grad():
                best_pv = pv.copy()
                best_pt = model(tt)[0].cpu().numpy()
            best_ap = float(ap)
    return best_pv, best_pt, best_ap


def score_ensemble(pv_rows, pt_rows):
    pv, pt = np.mean(pv_rows, axis=0), np.mean(pt_rows, axis=0)
    threshold, validation_f1 = V.best_f1_thr(pv, YV)
    score, pred = V.score(YTE, pt, threshold)
    return score, pred, validation_f1


def main():
    narrow_raw = R.make_space(False, "masked")[:3]
    narrow_padded = padded_narrow_space()
    wide = (V.Xtr, V.Xv, V.Xte)
    report = {
        "protocol": (
            "Same records, temporal partitions, outcome masking, classifiers, classifier "
            "hyperparameters and validation-F1 threshold rule in D=44 and D=236 spaces. "
            "The Deep MoE uses the same selected 26-token architecture and trainable "
            "parameter count; missing narrow word/character slots are zero padded."
        ),
        "spaces": {
            "narrow": {"D_observed": 44, "D_model_input_after_zero_padding": 236,
                       "tabular": 12, "word_svd": 32, "char_svd": 0},
            "wide": PRIMARY["feature_space"],
        },
        "deep_moe_fixed_architecture": {},
        "baselines": {},
    }

    print("=== Deep MoE, fixed architecture and parameter count ===", flush=True)
    deep_probs = {}
    for label, x in [("narrow", narrow_padded), ("wide", wide)]:
        pv_rows, pt_rows, aps = [], [], []
        for seed in SEEDS:
            pv, pt, ap = train_deep(*x, seed)
            pv_rows.append(pv); pt_rows.append(pt); aps.append(ap)
            print("  %-6s seed %-4d validation AP %.4f" % (label, seed, ap), flush=True)
        score, pred, validation_f1 = score_ensemble(pv_rows, pt_rows)
        deep_probs[label] = pred
        report["deep_moe_fixed_architecture"][label] = {
            "validation_F1": validation_f1, "test": score,
            "best_validation_AP_per_seed": aps,
        }
        print("  %-6s ensemble F1 %.4f" % (label, score["F1"]), flush=True)
    d0 = report["deep_moe_fixed_architecture"]["narrow"]["test"]["F1"]
    d1 = report["deep_moe_fixed_architecture"]["wide"]["test"]["F1"]
    report["deep_moe_fixed_architecture"]["wide_minus_narrow_F1"] = d1 - d0
    report["deep_moe_fixed_architecture"]["paired_mcnemar"] = paired(
        deep_probs["narrow"], deep_probs["wide"]
    )

    print("\n=== Conventional models, identical hyperparameters ===", flush=True)
    for name in baseline_factory():
        rows, preds = {}, {}
        for label, x in [("narrow", narrow_raw), ("wide", wide)]:
            clf = baseline_factory()[name]
            clf.fit(x[0], YTR)
            pv = clf.predict_proba(x[1])[:, 1]
            pt = clf.predict_proba(x[2])[:, 1]
            threshold, validation_f1 = V.best_f1_thr(pv, YV)
            score, pred = V.score(YTE, pt, threshold)
            rows[label] = {"validation_F1": validation_f1, "test": score}
            preds[label] = pred
        rows["wide_minus_narrow_F1"] = rows["wide"]["test"]["F1"] - rows["narrow"]["test"]["F1"]
        rows["paired_mcnemar"] = paired(preds["narrow"], preds["wide"])
        report["baselines"][name] = rows
        print("  %-23s %.4f -> %.4f (%+.4f)" % (
            name, rows["narrow"]["test"]["F1"], rows["wide"]["test"]["F1"],
            rows["wide_minus_narrow_F1"]), flush=True)

    deltas = [report["deep_moe_fixed_architecture"]["wide_minus_narrow_F1"]]
    deltas.extend(v["wide_minus_narrow_F1"] for v in report["baselines"].values())
    report["summary"] = {
        "n_models": len(deltas),
        "models_improved": int(sum(v > 0 for v in deltas)),
        "mean_F1_change": float(np.mean(deltas)),
        "minimum_F1_change": float(np.min(deltas)),
        "maximum_F1_change": float(np.max(deltas)),
    }
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print("\n[WROTE] %s" % OUT, flush=True)


if __name__ == "__main__":
    main()
