from __future__ import annotations
from paths import get_data_path, get_results_path
"""
Contextual-embedding comparator: all-MiniLM-L6-v2 with Deep MoE and Baselines.

Evaluates our Deep MoE v2 architecture (28-token attention, 8 SiLU experts, 5-seed ensemble)
along with Logistic Regression and SVM (RBF) over the fused representation:
  12 admissible tabular features + 384-D all-MiniLM-L6-v2 embeddings (D = 396)

Outputs:
  Codes/minilm_embeddings_cache.npz
  Codes/verified_contextual_embedding_results.json
"""

import json
import os
import sys

# Bypass broken torchvision C++ registration on Python 3.13
sys.modules["torchvision"] = None
sys.modules["torchvision.transforms"] = None

from importlib.metadata import version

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
from transformers import AutoModel, AutoTokenizer

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import deepmoe_v2 as V
import rerun_leakage_audit as R

MODEL_ID = "sentence-transformers/all-MiniLM-L6-v2"
OUT = get_results_path("verified_contextual_embedding_results.json")
CACHE_FILE = get_data_path("minilm_embeddings_cache.npz")
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
BATCH_SIZE = 96 if DEVICE.type == "cuda" else 24
MAX_LENGTH = 192
SEEDS = [42, 101, 2024, 7, 123]


def encode(texts, tokenizer, model):
    rows = []
    texts = list(texts)
    for start in range(0, len(texts), BATCH_SIZE):
        batch = texts[start : start + BATCH_SIZE]
        toks = tokenizer(
            batch,
            padding=True,
            truncation=True,
            max_length=MAX_LENGTH,
            return_tensors="pt",
        )
        toks = {k: v.to(DEVICE) for k, v in toks.items()}
        with torch.no_grad():
            hidden = model(**toks).last_hidden_state
            mask = toks["attention_mask"].unsqueeze(-1).expand(hidden.size()).float()
            pooled = (hidden * mask).sum(1) / mask.sum(1).clamp(min=1e-9)
            pooled = F.normalize(pooled, p=2, dim=1)
        rows.append(pooled.cpu().numpy().astype(np.float32))
        print("  encoded %d/%d" % (min(start + BATCH_SIZE, len(texts)), len(texts)), flush=True)
    return np.vstack(rows)


def get_embeddings():
    if os.path.exists(CACHE_FILE):
        print("Loading cached MiniLM embeddings from %s" % CACHE_FILE, flush=True)
        c = np.load(CACHE_FILE)
        return c["train"], c["val"], c["test"]
    
    print("Loading %s..." % MODEL_ID, flush=True)
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModel.from_pretrained(MODEL_ID).to(DEVICE)
    model.eval()
    
    frames = [R.train_df, R.val_df, R.test_df]
    texts = [R.mask_text(d["Final Narrative"]).fillna("").astype(str) for d in frames]
    embeddings = []
    for label, block in zip(["train", "validation", "test"], texts):
        print("\nEncoding %s narratives..." % label, flush=True)
        embeddings.append(encode(block, tokenizer, model))
        
    np.savez_compressed(CACHE_FILE, train=embeddings[0], val=embeddings[1], test=embeddings[2])
    print("Saved MiniLM embeddings to %s" % CACHE_FILE, flush=True)
    return embeddings[0], embeddings[1], embeddings[2]


def spans_for_contextual(n_tab=12, n_emb=384, chunk=24):
    spans = [(i, i + 1) for i in range(n_tab)]
    o = n_tab
    for s in range(0, n_emb, chunk):
        spans.append((o + s, o + min(s + chunk, n_emb)))
    return spans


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
    print("="*70)
    print("Contextual Embeddings (all-MiniLM-L6-v2) + Deep MoE & Baselines")
    print("="*70)
    
    emb_tr, emb_v, emb_te = get_embeddings()
    
    # 12 admissible structured fields
    base = R.ANTECEDENT_NUM + R.TEMPORAL
    scaler = StandardScaler()
    tab_tr = scaler.fit_transform(R.train_df[base].to_numpy(dtype=float))
    tab_v = scaler.transform(R.val_df[base].to_numpy(dtype=float))
    tab_te = scaler.transform(R.test_df[base].to_numpy(dtype=float))
    
    xtr = np.hstack([tab_tr, emb_tr])
    xv = np.hstack([tab_v, emb_v])
    xte = np.hstack([tab_te, emb_te])
    ytr, yv, yte = R.y_tr, R.y_v, R.y_te
    
    print(f"\nFused Representation: D = {xtr.shape[1]} (Tabular {tab_tr.shape[1]} + MiniLM {emb_tr.shape[1]})", flush=True)
    
    # 1. Evaluate Conventional Baselines
    classifiers = {
        "Contextual Logistic Regression": LogisticRegression(max_iter=3000, random_state=42),
        "Contextual SVM (RBF)": SVC(kernel="rbf", probability=True, random_state=42),
    }
    results = {}
    for name, clf in classifiers.items():
        print(f"\nTraining {name}...", flush=True)
        clf.fit(xtr, ytr)
        pv = clf.predict_proba(xv)[:, 1]
        pt = clf.predict_proba(xte)[:, 1]
        threshold, validation_f1 = V.best_f1_thr(pv, yv)
        score, pred = V.score(yte, pt, threshold)
        results[name] = {
            "validation_F1": validation_f1,
            "threshold": threshold,
            "test": score,
        }
        print(
            f"  [TEST] F1={score['F1']:.4f} | Recall={score['Recall']:.4f} | "
            f"Precision={score['Precision']:.4f} | ROC-AUC={score['ROC_AUC']:.4f} | PR-AUC={score['PR_AUC']:.4f}",
            flush=True,
        )
        
    # 2. Evaluate Our Deep MoE v2 Architecture on MiniLM Representation
    print("\nTraining Deep MoE v2 on MiniLM Representation (5 Seeds Ensemble)...", flush=True)
    primary = json.load(open(get_results_path("verified_v2_results.json"), encoding="utf-8"))
    cfg = primary["selected_config"]
    spans = spans_for_contextual(n_tab=tab_tr.shape[1], n_emb=emb_tr.shape[1], chunk=24)
    print(f"  Feature token count: {len(spans)} tokens", flush=True)
    
    val_preds, test_preds = [], []
    for sd in SEEDS:
        print(f"  Seed {sd}...", flush=True)
        pv, pt = train_eval_deepmoe(xtr, xv, xte, ytr, yv, spans, cfg, sd, epochs=45)
        val_preds.append(pv)
        test_preds.append(pt)
        
    ens_pv = np.mean(val_preds, axis=0)
    ens_pt = np.mean(test_preds, axis=0)
    moe_thr, moe_val_f1 = V.best_f1_thr(ens_pv, yv)
    moe_score, moe_pred = V.score(yte, ens_pt, moe_thr)
    
    results["Contextual Deep MoE (Proposed)"] = {
        "validation_F1": moe_val_f1,
        "threshold": moe_thr,
        "test": moe_score,
        "seeds": SEEDS,
    }
    print(
        f"\n  [DEEP MoE on MiniLM] F1={moe_score['F1']:.4f} | Recall={moe_score['Recall']:.4f} | "
        f"Precision={moe_score['Precision']:.4f} | ROC-AUC={moe_score['ROC_AUC']:.4f} | PR-AUC={moe_score['PR_AUC']:.4f}",
        flush=True,
    )
    
    report = {
        "protocol": (
            "Frozen sentence-transformer (all-MiniLM-L6-v2) embeddings of outcome-masked narratives + "
            "12 admissible tabular variables; train 2015-2022, val 2023, test 2024-2025; "
            "thresholds calibrated on validation F1; 5-seed ensemble for Deep MoE. Nature and Part of Body excluded."
        ),
        "encoder": {
            "model_id": MODEL_ID,
            "hidden_dimension": int(emb_tr.shape[1]),
            "maximum_tokens": MAX_LENGTH,
            "fine_tuned": False,
        },
        "feature_dimension": int(xtr.shape[1]),
        "results": results,
        "wide_tfidf_comparators": {
            "Deep MoE (v2)": primary["v2_test"],
            "SVM (RBF)": primary["baselines"]["SVM (RBF)"],
            "Logistic Regression": primary["baselines"]["Logistic Regression"],
        },
    }
    
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print("\n[WROTE] %s" % OUT, flush=True)


if __name__ == "__main__":
    main()
