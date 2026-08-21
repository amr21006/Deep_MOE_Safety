from __future__ import annotations
"""
Run Full SOTA Benchmark on Contextual Neural Embeddings (all-MiniLM-L6-v2, D=396).

Evaluates:
  1. Deep MoE v2 (Proposed, 5-seed ensemble)
  2. CatBoost (GBDT SOTA)
  3. XGBoost (GBDT SOTA)
  4. LightGBM (GBDT SOTA)
  5. HistGradientBoosting (GBDT)
  6. Random Forest
  7. Extra Trees
  8. SVM (RBF)
  9. Logistic Regression
  10. Monolithic MLP (PyTorch GPU)
  11. AdaBoost
  12. K-Nearest Neighbors

All evaluated under:
  - Strict temporal out-of-time split (Train <= 2022, Val 2023, Test 2024-2025)
  - Strict outcome code exclusion (Nature & Part of Body excluded)
  - 12-root lexical narrative masking
  - Standardized validation threshold calibration (Youden's J / Best F1 on Val 2023)
  - Paired McNemar tests vs Deep MoE v2

Outputs:
  Codes/verified_contextual_embedding_results.json
"""

import json
import os
import sys

# Bypass broken torchvision C++ registration on Python 3.13
sys.modules["torchvision"] = None
sys.modules["torchvision.transforms"] = None

import numpy as np
import torch
import torch.nn as nn
from sklearn.ensemble import (
    AdaBoostClassifier,
    ExtraTreesClassifier,
    HistGradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from statsmodels.stats.contingency_tables import mcnemar
from torch.utils.data import DataLoader, TensorDataset
from catboost import CatBoostClassifier
from lightgbm import LGBMClassifier
from xgboost import XGBClassifier

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import deepmoe_v2 as V
import rerun_leakage_audit as R

from paths import get_data_path, get_results_path
CACHE_FILE = get_data_path("minilm_embeddings_cache.npz")
OUT_JSON = get_results_path("verified_contextual_embedding_results.json")
PRIMARY_JSON = get_results_path("verified_v2_results.json")
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
SEEDS = [42, 101, 2024, 7, 123]


def eval_metrics(y_true, scores, threshold):
    preds = (scores >= threshold).astype(int)
    cm = confusion_matrix(y_true, preds)
    tn, fp, fn, tp = cm.ravel()
    prec = precision_score(y_true, preds, zero_division=0)
    rec = recall_score(y_true, preds, zero_division=0)
    f1 = f1_score(y_true, preds, zero_division=0)
    roc = roc_auc_score(y_true, scores)
    pr = average_precision_score(y_true, scores)
    spec = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    return {
        "F1": float(f1),
        "Recall": float(rec),
        "Precision": float(prec),
        "ROC_AUC": float(roc),
        "PR_AUC": float(pr),
        "Specificity": float(spec),
        "TP": int(tp),
        "FP": int(fp),
        "FN": int(fn),
        "TN": int(tn),
        "preds": preds,
        "scores": scores,
    }


def mcnemar_test(y_true, pred_a, pred_b):
    a_ok = (pred_a == y_true)
    b_ok = (pred_b == y_true)
    table = [
        [int(np.sum(a_ok & b_ok)), int(np.sum(a_ok & ~b_ok))],
        [int(np.sum(~a_ok & b_ok)), int(np.sum(~a_ok & ~b_ok))],
    ]
    test = mcnemar(table, exact=False, correction=True)
    return {
        "contingency_table": table,
        "chi2": float(test.statistic),
        "p_value": float(test.pvalue),
        "significant": bool(test.pvalue < 0.05),
    }


# ------------------------------------------------------------- Monolithic MLP
class MonolithicMLP(nn.Module):
    def __init__(self, in_dim, hidden=128, dropout=0.15):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, hidden // 2),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden // 2, 1),
            nn.Sigmoid(),
        )

    def forward(self, x):
        return self.net(x).squeeze(-1)


def train_mlp(xtr, ytr, xv, yv, xte, seed=42, epochs=35):
    torch.manual_seed(seed)
    np.random.seed(seed)
    m = MonolithicMLP(xtr.shape[1]).to(DEVICE)
    opt = torch.optim.AdamW(m.parameters(), lr=1e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    lf = V.FocalLoss(0.85, 3.0)
    dl = DataLoader(
        TensorDataset(torch.tensor(xtr, dtype=torch.float32), torch.tensor(ytr, dtype=torch.float32)),
        batch_size=256,
        shuffle=True,
        drop_last=True,
    )
    Tv = torch.tensor(xv, dtype=torch.float32).to(DEVICE)
    Tt = torch.tensor(xte, dtype=torch.float32).to(DEVICE)
    best_ap, best_preds = -1.0, None
    for _ in range(epochs):
        m.train()
        for bx, by in dl:
            bx, by = bx.to(DEVICE), by.to(DEVICE)
            opt.zero_grad()
            out = m(bx)
            loss = lf(out, by)
            loss.backward()
            opt.step()
        sched.step()
        m.eval()
        with torch.no_grad():
            pv = m(Tv).cpu().numpy()
        ap = average_precision_score(yv, pv)
        if ap > best_ap:
            with torch.no_grad():
                best_preds = (pv.copy(), m(Tt).cpu().numpy())
            best_ap = ap
    return best_preds


# ------------------------------------------------------------- Deep MoE v2
def train_eval_deepmoe(Xtr, Xv, Xte, ytr, yv, spans, cfg, seed, epochs=45):
    torch.manual_seed(seed)
    np.random.seed(seed)
    V.USE_ATTENTION = True
    m = V.DeepMoEv2(
        spans,
        d_model=cfg["d_model"],
        heads=cfg["heads"],
        num_experts=cfg["K"],
        hidden=cfg["hidden"],
        temperature=cfg["tau"],
        dropout=cfg["dropout"],
    ).to(DEVICE)
    opt = torch.optim.AdamW(m.parameters(), lr=cfg["lr"], weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    lf = V.FocalLoss(cfg["alpha"], cfg["gamma"])
    dl = DataLoader(
        TensorDataset(torch.tensor(Xtr, dtype=torch.float32), torch.tensor(ytr, dtype=torch.float32)),
        batch_size=256,
        shuffle=True,
        drop_last=True,
    )
    Tv = torch.tensor(Xv, dtype=torch.float32).to(DEVICE)
    Tt = torch.tensor(Xte, dtype=torch.float32).to(DEVICE)
    best_ap, best = -1.0, None
    for _ in range(epochs):
        m.train()
        for bx, by in dl:
            bx, by = bx.to(DEVICE), by.to(DEVICE)
            opt.zero_grad()
            out, gate = m(bx)
            loss = lf(out, by) + cfg["lb"] * V.load_balance(gate)
            loss.backward()
            nn.utils.clip_grad_norm_(m.parameters(), 1.0)
            opt.step()
        sched.step()
        m.eval()
        with torch.no_grad():
            pv = m(Tv)[0].cpu().numpy()
        ap = average_precision_score(yv, pv)
        if ap > best_ap:
            with torch.no_grad():
                best = (pv.copy(), m(Tt)[0].cpu().numpy())
            best_ap = ap
    return best


def main():
    print("=" * 75, flush=True)
    print("RUNNING FULL SOTA BENCHMARK ON CONTEXTUAL NEURAL EMBEDDINGS (MiniLM, D=396)", flush=True)
    print("=" * 75, flush=True)

    c = np.load(CACHE_FILE)
    emb_tr, emb_v, emb_te = c["train"], c["val"], c["test"]

    base = R.ANTECEDENT_NUM + R.TEMPORAL
    scaler = StandardScaler()
    tab_tr = scaler.fit_transform(R.train_df[base].to_numpy(dtype=float))
    tab_v = scaler.transform(R.val_df[base].to_numpy(dtype=float))
    tab_te = scaler.transform(R.test_df[base].to_numpy(dtype=float))

    xtr = np.hstack([tab_tr, emb_tr])
    xv = np.hstack([tab_v, emb_v])
    xte = np.hstack([tab_te, emb_te])
    ytr, yv, yte = R.y_tr, R.y_v, R.y_te

    print(f"Data Shapes: Train={xtr.shape}, Val={xv.shape}, Test={xte.shape}", flush=True)

    models = {}

    # 1. Proposed: Deep MoE v2 (5 seeds)
    print("\n[1/12] Training Deep MoE v2 (Proposed, 5-seed ensemble)...", flush=True)
    primary_data = json.load(open(PRIMARY_JSON, encoding="utf-8"))
    cfg = primary_data["selected_config"]
    spans = [(i, i + 1) for i in range(12)]
    for s in range(0, 384, 24):
        spans.append((12 + s, 12 + min(s + 24, 384)))

    v_preds, t_preds = [], []
    for sd in SEEDS:
        print(f"  Seed {sd}...", flush=True)
        pv, pt = train_eval_deepmoe(xtr, xv, xte, ytr, yv, spans, cfg, sd, epochs=45)
        v_preds.append(pv)
        t_preds.append(pt)
    pv_moe = np.mean(v_preds, axis=0)
    pt_moe = np.mean(t_preds, axis=0)
    thr_moe, _ = V.best_f1_thr(pv_moe, yv)
    models["Deep MoE (Proposed)"] = {"pv": pv_moe, "pt": pt_moe, "thr": thr_moe}

    # 2. CatBoost
    print("\n[2/12] Training CatBoost (GBDT SOTA)...", flush=True)
    cb = CatBoostClassifier(iterations=300, learning_rate=0.08, depth=6, verbose=0, random_seed=42)
    cb.fit(xtr, ytr, eval_set=(xv, yv), early_stopping_rounds=25, verbose=0)
    pv_cb = cb.predict_proba(xv)[:, 1]
    pt_cb = cb.predict_proba(xte)[:, 1]
    thr_cb, _ = V.best_f1_thr(pv_cb, yv)
    models["CatBoost"] = {"pv": pv_cb, "pt": pt_cb, "thr": thr_cb}

    # 3. XGBoost
    print("[3/12] Training XGBoost (GBDT SOTA)...", flush=True)
    xgb = XGBClassifier(n_estimators=250, max_depth=6, learning_rate=0.08, eval_metric="logloss", random_state=42)
    xgb.fit(xtr, ytr, eval_set=[(xv, yv)], verbose=0)
    pv_xgb = xgb.predict_proba(xv)[:, 1]
    pt_xgb = xgb.predict_proba(xte)[:, 1]
    thr_xgb, _ = V.best_f1_thr(pv_xgb, yv)
    models["XGBoost"] = {"pv": pv_xgb, "pt": pt_xgb, "thr": thr_xgb}

    # 4. LightGBM
    print("[4/12] Training LightGBM (GBDT SOTA)...", flush=True)
    lgb = LGBMClassifier(n_estimators=250, max_depth=6, learning_rate=0.08, random_state=42, verbose=-1)
    lgb.fit(xtr, ytr, eval_set=[(xv, yv)], callbacks=[])
    pv_lgb = lgb.predict_proba(xv)[:, 1]
    pt_lgb = lgb.predict_proba(xte)[:, 1]
    thr_lgb, _ = V.best_f1_thr(pv_lgb, yv)
    models["LightGBM"] = {"pv": pv_lgb, "pt": pt_lgb, "thr": thr_lgb}

    # 5. HistGradientBoosting (Fast GBDT)
    print("[5/12] Training HistGradientBoosting...", flush=True)
    hgb = HistGradientBoostingClassifier(max_iter=150, max_depth=6, learning_rate=0.08, random_state=42)
    hgb.fit(xtr, ytr)
    pv_hgb = hgb.predict_proba(xv)[:, 1]
    pt_hgb = hgb.predict_proba(xte)[:, 1]
    thr_hgb, _ = V.best_f1_thr(pv_hgb, yv)
    models["Gradient Boosting"] = {"pv": pv_hgb, "pt": pt_hgb, "thr": thr_hgb}

    # 6. SVM (RBF)
    print("[6/12] Training SVM (RBF Kernel SOTA)...", flush=True)
    svm = SVC(kernel="rbf", random_state=42)
    svm.fit(xtr, ytr)
    pv_svm = svm.decision_function(xv)
    pt_svm = svm.decision_function(xte)
    thr_svm, _ = V.best_f1_thr(pv_svm, yv)
    models["SVM (RBF)"] = {"pv": pv_svm, "pt": pt_svm, "thr": thr_svm}

    # 7. Logistic Regression
    print("[7/12] Training Logistic Regression (Linear SOTA)...", flush=True)
    lr = LogisticRegression(max_iter=3000, random_state=42)
    lr.fit(xtr, ytr)
    pv_lr = lr.predict_proba(xv)[:, 1]
    pt_lr = lr.predict_proba(xte)[:, 1]
    thr_lr, _ = V.best_f1_thr(pv_lr, yv)
    models["Logistic Regression"] = {"pv": pv_lr, "pt": pt_lr, "thr": thr_lr}

    # 8. Monolithic MLP
    print("[8/12] Training Monolithic MLP...", flush=True)
    pv_mlp, pt_mlp = train_mlp(xtr, ytr, xv, yv, xte, seed=42, epochs=35)
    thr_mlp, _ = V.best_f1_thr(pv_mlp, yv)
    models["Monolithic MLP"] = {"pv": pv_mlp, "pt": pt_mlp, "thr": thr_mlp}

    # 9. Random Forest
    print("[9/12] Training Random Forest...", flush=True)
    rf = RandomForestClassifier(n_estimators=150, max_depth=12, n_jobs=-1, random_state=42)
    rf.fit(xtr, ytr)
    pv_rf = rf.predict_proba(xv)[:, 1]
    pt_rf = rf.predict_proba(xte)[:, 1]
    thr_rf, _ = V.best_f1_thr(pv_rf, yv)
    models["Random Forest"] = {"pv": pv_rf, "pt": pt_rf, "thr": thr_rf}

    # 10. Extra Trees
    print("[10/12] Training Extra Trees...", flush=True)
    et = ExtraTreesClassifier(n_estimators=150, max_depth=12, n_jobs=-1, random_state=42)
    et.fit(xtr, ytr)
    pv_et = et.predict_proba(xv)[:, 1]
    pt_et = et.predict_proba(xte)[:, 1]
    thr_et, _ = V.best_f1_thr(pv_et, yv)
    models["Extra Trees"] = {"pv": pv_et, "pt": pt_et, "thr": thr_et}

    # 11. AdaBoost
    print("[11/12] Training AdaBoost...", flush=True)
    ada = AdaBoostClassifier(n_estimators=80, random_state=42)
    ada.fit(xtr, ytr)
    pv_ada = ada.predict_proba(xv)[:, 1]
    pt_ada = ada.predict_proba(xte)[:, 1]
    thr_ada, _ = V.best_f1_thr(pv_ada, yv)
    models["AdaBoost"] = {"pv": pv_ada, "pt": pt_ada, "thr": thr_ada}

    # 12. KNN
    print("[12/12] Training K-Nearest Neighbors...", flush=True)
    knn = KNeighborsClassifier(n_neighbors=15, n_jobs=-1)
    knn.fit(xtr, ytr)
    pv_knn = knn.predict_proba(xv)[:, 1]
    pt_knn = knn.predict_proba(xte)[:, 1]
    thr_knn, _ = V.best_f1_thr(pv_knn, yv)
    models["K-Nearest Neighbors"] = {"pv": pv_knn, "pt": pt_knn, "thr": thr_knn}

    print("\n" + "=" * 105, flush=True)
    print(f"{'Model':<25} | {'Thr':<6} | {'Precision':<10} | {'Recall':<10} | {'F1-Score':<10} | {'ROC-AUC':<8} | {'PR-AUC':<8} | {'TP/267':<6} | {'FP':<5} | {'FN':<5}")
    print("-" * 105, flush=True)

    results = {}
    deepmoe_preds = None

    # Evaluate all
    for name, data in models.items():
        val_m = eval_metrics(yv, data["pv"], data["thr"])
        test_m = eval_metrics(yte, data["pt"], data["thr"])
        if name == "Deep MoE (Proposed)":
            deepmoe_preds = test_m["preds"]

        results[name] = {
            "threshold": float(data["thr"]),
            "val": {k: v for k, v in val_m.items() if k not in ["preds", "scores"]},
            "test": {k: v for k, v in test_m.items() if k not in ["preds", "scores"]},
            "preds": test_m["preds"].tolist(),
        }

        print(f"{name:<25} | {data['thr']:<6.4f} | {test_m['Precision']*100:<9.2f}% | {test_m['Recall']*100:<9.2f}% | {test_m['F1']:<10.4f} | {test_m['ROC_AUC']:<8.4f} | {test_m['PR_AUC']:<8.4f} | {test_m['TP']:<6} | {test_m['FP']:<5} | {test_m['FN']:<5}")

    print("=" * 105, flush=True)

    # Paired McNemar vs Deep MoE
    print("\nPAIRED MCNEMAR TESTS VS DEEP MOE (PROPOSED):")
    mcnemar_dict = {}
    for name, data in results.items():
        if name == "Deep MoE (Proposed)":
            continue
        test_preds = np.array(data["preds"])
        mc = mcnemar_test(yte, deepmoe_preds, test_preds)
        mcnemar_dict[name] = mc
        sig_str = "**Significant (p<0.05)**" if mc["significant"] else "Not Significant"
        print(f"  Deep MoE vs {name:<22} : chi2 = {mc['chi2']:<7.4f}, p = {mc['p_value']:<7.4f} ({sig_str})")

    # Clean preds from json
    for k in results:
        del results[k]["preds"]

    # Match Wide TF-IDF models from primary JSON
    wide_data = json.load(open(PRIMARY_JSON, encoding="utf-8"))
    wide_moe = wide_data.get("v2_test", {})

    payload = {
        "timestamp": "2026-08-18",
        "representation": "sentence-transformers/all-MiniLM-L6-v2 (384-D) + Tabular (12-D)",
        "feature_dimension": 396,
        "temporal_partitions": {
            "train": "2015-2022 (N=14,138)",
            "val": "2023 (N=1,626)",
            "test": "2024-2025 (N=1,899, 267 Amputations)",
        },
        "models": results,
        "mcnemar_paired_vs_deep_moe": mcnemar_dict,
        "wide_tfidf_reference": {
            "Deep MoE (v2)": wide_moe,
        },
    }

    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    print(f"\n[DONE] Saved full MiniLM SOTA benchmark results to: {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
