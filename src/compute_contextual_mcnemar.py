from __future__ import annotations
from paths import get_data_path, get_results_path
"""
Compute McNemar Paired Tests for Contextual Embeddings vs Primary Deep MoE.

Calculates:
1. Contextual Deep MoE vs Contextual Logistic Regression
2. Contextual Deep MoE vs Contextual SVM (RBF)
3. Contextual Deep MoE vs Wide Primary Deep MoE (v2)

Updates:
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
import torch.nn.functional as F
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.metrics import average_precision_score
from statsmodels.stats.contingency_tables import mcnemar
from torch.utils.data import DataLoader, TensorDataset

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import deepmoe_v2 as V
import rerun_leakage_audit as R

CTX_JSON = get_results_path("verified_contextual_embedding_results.json")
CACHE_FILE = get_data_path("minilm_embeddings_cache.npz")
PRIMARY_JSON = get_results_path("verified_v2_results.json")
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
SEEDS = [42, 101, 2024, 7, 123]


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
        "chi2_continuity_corrected": float(test.statistic),
        "p_value": float(test.pvalue),
        "significant_at_0.05": bool(test.pvalue < 0.05),
    }


def main():
    print("Loading contextual data & running paired McNemar tests...", flush=True)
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
    
    # 1. LogReg
    print("Fitting Logistic Regression...", flush=True)
    lr = LogisticRegression(max_iter=3000, random_state=42).fit(xtr, ytr)
    pv_lr = lr.predict_proba(xv)[:, 1]
    pt_lr = lr.predict_proba(xte)[:, 1]
    thr_lr, _ = V.best_f1_thr(pv_lr, yv)
    pred_lr = (pt_lr >= thr_lr).astype(int)
    
    # 2. SVM (Fast decision function scoring)
    print("Fitting SVM (RBF)...", flush=True)
    svm = SVC(kernel="rbf", random_state=42).fit(xtr, ytr)
    pv_svm = svm.decision_function(xv)
    pt_svm = svm.decision_function(xte)
    thr_svm, _ = V.best_f1_thr(pv_svm, yv)
    pred_svm = (pt_svm >= thr_svm).astype(int)
    
    # 3. Contextual Deep MoE
    print("Training Contextual Deep MoE (5 seeds)...", flush=True)
    primary_data = json.load(open(PRIMARY_JSON, encoding="utf-8"))
    cfg = primary_data["selected_config"]
    spans = [(i, i + 1) for i in range(12)]
    for s in range(0, 384, 24):
        spans.append((12 + s, 12 + min(s + 24, 384)))
        
    val_preds, test_preds = [], []
    for sd in SEEDS:
        print(f"  Seed {sd}...", flush=True)
        pv, pt = train_eval_deepmoe(xtr, xv, xte, ytr, yv, spans, cfg, sd, epochs=45)
        val_preds.append(pv)
        test_preds.append(pt)
        
    ens_pv = np.mean(val_preds, axis=0)
    ens_pt = np.mean(test_preds, axis=0)
    moe_thr, _ = V.best_f1_thr(ens_pv, yv)
    pred_moe = (ens_pt >= moe_thr).astype(int)
    
    # 4. Wide Primary Model Predictions
    print("Training Wide Deep MoE (5 seeds)...", flush=True)
    wide_tr, wide_v, wide_te = V.Xtr, V.Xv, V.Xte
    wide_spans = V.SPANS
    wide_val_preds, wide_test_preds = [], []
    for sd in SEEDS:
        print(f"  Wide Seed {sd}...", flush=True)
        pv_w, pt_w = train_eval_deepmoe(wide_tr, wide_v, wide_te, ytr, yv, wide_spans, cfg, sd, epochs=45)
        wide_val_preds.append(pv_w)
        wide_test_preds.append(pt_w)
        
    wide_ens_pv = np.mean(wide_val_preds, axis=0)
    wide_ens_pt = np.mean(wide_test_preds, axis=0)
    wide_moe_thr, _ = V.best_f1_thr(wide_ens_pv, yv)
    pred_wide_moe = (wide_ens_pt >= wide_moe_thr).astype(int)
    
    # Paired McNemar Tests
    mc_vs_ctx_lr = mcnemar_test(yte, pred_moe, pred_lr)
    mc_vs_ctx_svm = mcnemar_test(yte, pred_moe, pred_svm)
    mc_vs_wide_moe = mcnemar_test(yte, pred_moe, pred_wide_moe)
    
    print("\n" + "="*70)
    print("McNemar Paired Tests:")
    print("  Contextual Deep MoE vs Contextual LogReg : chi2 = %.4f, p = %.4f (sig = %s)" % (
        mc_vs_ctx_lr["chi2_continuity_corrected"], mc_vs_ctx_lr["p_value"], mc_vs_ctx_lr["significant_at_0.05"]
    ))
    print("  Contextual Deep MoE vs Contextual SVM    : chi2 = %.4f, p = %.4f (sig = %s)" % (
        mc_vs_ctx_svm["chi2_continuity_corrected"], mc_vs_ctx_svm["p_value"], mc_vs_ctx_svm["significant_at_0.05"]
    ))
    print("  Contextual Deep MoE vs Wide Deep MoE     : chi2 = %.4f, p = %.4f (sig = %s)" % (
        mc_vs_wide_moe["chi2_continuity_corrected"], mc_vs_wide_moe["p_value"], mc_vs_wide_moe["significant_at_0.05"]
    ))
    print("="*70 + "\n")
    
    ctx_data = json.load(open(CTX_JSON, encoding="utf-8"))
    ctx_data["mcnemar_paired_tests"] = {
        "contextual_deep_moe_vs_contextual_logreg": mc_vs_ctx_lr,
        "contextual_deep_moe_vs_contextual_svm": mc_vs_ctx_svm,
        "contextual_deep_moe_vs_wide_deep_moe": mc_vs_wide_moe,
    }
    
    with open(CTX_JSON, "w", encoding="utf-8") as f:
        json.dump(ctx_data, f, indent=2)
    print("Updated %s with McNemar paired test statistics." % CTX_JSON, flush=True)


if __name__ == "__main__":
    main()
