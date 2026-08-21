from paths import get_data_path, get_results_path
"""
Complete the wide-representation analysis so the manuscript can report it as the
primary configuration.

The v2 run established the benchmark and seed stability in the wide
leakage-controlled representation. This script adds the remaining analyses the
manuscript needs at the same operating point:

  * information-regime decomposition (Regime 0 / I / II / III) in the wide space;
  * 1,000-resample bootstrap interval at the reported operating point;
  * prevalence-adjusted PPV for deployment base rates;
  * component ablation attributing the result to expert routing.

Output: Codes/verified_wide_complete_results.json
"""
import json
import os
import sys

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (f1_score, recall_score, precision_score, roc_auc_score,
                             precision_recall_curve, auc, confusion_matrix,
                             average_precision_score)

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import rerun_leakage_audit as R
import deepmoe_v2 as V                     # reuses the v2 model, spans and helpers

OUT = get_results_path('verified_wide_complete_results.json')
y_tr, y_v, y_te = R.y_tr, R.y_v, R.y_te
BEST = json.load(open(get_results_path('verified_v2_results.json'),
                      encoding='utf-8'))['selected_config']
SEEDS = [42, 101, 2024, 7, 123]
print('reusing selected v2 configuration: %s' % json.dumps(BEST), flush=True)

report = {'protocol': ('Wide leakage-controlled representation. Configuration and '
                       'threshold selected on the 2023 validation partition; test '
                       'partition evaluated once per configuration. Outcome-code fields '
                       'excluded except in the Regime 0 diagnostic.'),
          'selected_config': BEST, 'seeds': SEEDS}


# ------------------------------------------------------- regime feature spaces
def wide_space(include_codes, text):
    """text in {'none','masked','raw'}; mirrors deepmoe_v2.build_wide_space."""
    tr, va, te = R.train_df, R.val_df, R.test_df
    base = (R.OUTCOME_CODE_COLS if include_codes else []) + R.ANTECEDENT_NUM + R.TEMPORAL
    blocks = [[tr[base].to_numpy(dtype=float)],
              [va[base].to_numpy(dtype=float)],
              [te[base].to_numpy(dtype=float)]]
    nw = nc = 0
    if text != 'none':
        if text == 'masked':
            get = lambda d: R.mask_text(d['Final Narrative'])
        else:
            get = lambda d: d['Final Narrative'].fillna('').astype(str)
        word = TfidfVectorizer(max_features=4000, stop_words='english', min_df=2,
                               max_df=0.9, ngram_range=(1, 2), sublinear_tf=True)
        char = TfidfVectorizer(analyzer='char_wb', ngram_range=(3, 5),
                               max_features=3000, min_df=3, sublinear_tf=True)
        Aw, Bw, Cw = word.fit_transform(get(tr)), word.transform(get(va)), word.transform(get(te))
        Ac, Bc, Cc = char.fit_transform(get(tr)), char.transform(get(va)), char.transform(get(te))
        sw = TruncatedSVD(n_components=160, random_state=42)
        sc_ = TruncatedSVD(n_components=64, random_state=42)
        for i, (A, B, C, sv) in enumerate([(Aw, Bw, Cw, sw), (Ac, Bc, Cc, sc_)]):
            blocks[0].append(sv.fit_transform(A))
            blocks[1].append(sv.transform(B))
            blocks[2].append(sv.transform(C))
        nw, nc = 160, 64
    Xs = [np.hstack(b) for b in blocks]
    sc = StandardScaler()
    return (sc.fit_transform(Xs[0]), sc.transform(Xs[1]), sc.transform(Xs[2]),
            len(base), nw, nc)


def spans_for(n_tab, n_w, n_c, chunk=16):
    sp = [(i, i + 1) for i in range(n_tab)]
    o = n_tab
    for s in range(0, n_w, chunk):
        sp.append((o + s, o + min(s + chunk, n_w)))
    o = n_tab + n_w
    for s in range(0, n_c, chunk):
        sp.append((o + s, o + min(s + chunk, n_c)))
    return sp


def train_eval(Xtr, Xv, Xte, spans, cfg, seed, epochs=45, use_attn=True):
    torch.manual_seed(seed)
    np.random.seed(seed)
    from torch.utils.data import DataLoader, TensorDataset
    V.USE_ATTENTION = use_attn
    m = V.DeepMoEv2(spans, d_model=cfg['d_model'], heads=cfg['heads'],
                    num_experts=cfg['K'], hidden=cfg['hidden'],
                    temperature=cfg['tau'], dropout=cfg['dropout']).to(V.DEVICE)
    opt = torch.optim.AdamW(m.parameters(), lr=cfg['lr'], weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    lf = V.FocalLoss(cfg['alpha'], cfg['gamma'])
    dl = DataLoader(TensorDataset(torch.tensor(Xtr, dtype=torch.float32),
                                  torch.tensor(y_tr, dtype=torch.float32)),
                    batch_size=256, shuffle=True, drop_last=True)
    Tv = torch.tensor(Xv, dtype=torch.float32).to(V.DEVICE)
    Tt = torch.tensor(Xte, dtype=torch.float32).to(V.DEVICE)
    best_ap, best = -1.0, None
    for _ in range(epochs):
        m.train()
        for bx, by in dl:
            bx, by = bx.to(V.DEVICE), by.to(V.DEVICE)
            opt.zero_grad()
            out, gate = m(bx)
            loss = lf(out, by) + cfg['lb'] * V.load_balance(gate)
            loss.backward()
            nn.utils.clip_grad_norm_(m.parameters(), 1.0)
            opt.step()
        sched.step()
        m.eval()
        with torch.no_grad():
            pv = m(Tv)[0].cpu().numpy()
        ap = average_precision_score(y_v, pv)
        if ap > best_ap:
            with torch.no_grad():
                best = (pv.copy(), m(Tt)[0].cpu().numpy())
            best_ap = ap
    return best


def ens(Xtr, Xv, Xte, spans, cfg, use_attn=True):
    PV, PT = [], []
    for sd in SEEDS:
        pv, pt = train_eval(Xtr, Xv, Xte, spans, cfg, sd, use_attn=use_attn)
        PV.append(pv); PT.append(pt)
    return np.mean(PV, 0), np.mean(PT, 0)


# --------------------------------------------------------------- regimes
print('\n=== INFORMATION REGIMES (wide representation) ===', flush=True)
REGIMES = [('regime_0_outcome_codes', True, 'masked', 'Antecedent + outcome codes'),
           ('regime_1_structured_only', False, 'none', 'Antecedent only, no narrative'),
           ('regime_2_masked_narrative', False, 'masked', 'Antecedent + masked narrative'),
           ('regime_3_raw_narrative', False, 'raw', 'Antecedent + unmasked narrative')]
regs = {}
head_pt = head_thr = None
for key, codes, text, label in REGIMES:
    Xa, Xb, Xc, nt, nw, nc = wide_space(codes, text)
    sp = spans_for(nt, nw, nc)
    pv, pt = ens(Xa, Xb, Xc, sp, BEST)
    thr, _ = V.best_f1_thr(pv, y_v)
    s, _ = V.score(y_te, pt, thr)
    regs[key] = dict(s, feature_dimension=int(Xa.shape[1]), label=label)
    if key == 'regime_2_masked_narrative':
        head_pt, head_thr = pt, thr
    print('  %-28s D=%-4d F1=%.4f R=%.4f P=%.4f ROC=%.4f'
          % (label, Xa.shape[1], s['F1'], s['Recall'], s['Precision'], s['ROC_AUC']),
          flush=True)
report['regimes'] = regs

# --------------------------------------------------------------- bootstrap
print('\n=== BOOTSTRAP (1,000 resamples at the reported operating point) ===', flush=True)
pred = (head_pt >= head_thr).astype(int)
rng = np.random.default_rng(42)
n = len(y_te)
bf, br, bp = [], [], []
for _ in range(1000):
    idx = rng.integers(0, n, n)
    yt, yp = y_te[idx], pred[idx]
    if yt.sum() == 0:
        continue
    bf.append(f1_score(yt, yp, zero_division=0))
    br.append(recall_score(yt, yp, zero_division=0))
    bp.append(precision_score(yt, yp, zero_division=0))


def ci(v):
    v = np.asarray(v)
    return {'mean': float(v.mean()), 'sd': float(v.std(ddof=1)),
            'ci95_low': float(np.percentile(v, 2.5)),
            'ci95_high': float(np.percentile(v, 97.5))}


report['bootstrap'] = {'n_resamples': len(bf), 'threshold': float(head_thr),
                       'F1': ci(bf), 'Recall': ci(br), 'Precision': ci(bp)}
print('  F1 mean=%.4f  95%% CI [%.4f, %.4f]'
      % (report['bootstrap']['F1']['mean'], report['bootstrap']['F1']['ci95_low'],
         report['bootstrap']['F1']['ci95_high']), flush=True)

# ------------------------------------------------- prevalence sensitivity
h = regs['regime_2_masked_narrative']
se, sp_ = h['Recall'], h['Specificity']
rows = {}
for pi in [0.001, 0.005, 0.01, 0.02, 0.05, float(y_te.mean())]:
    fpr = 1 - sp_
    ppv = se * pi / (se * pi + fpr * (1 - pi))
    alarm = se * pi + fpr * (1 - pi)
    rows['%.4f' % pi] = {'prevalence': pi, 'PPV': float(ppv),
                         'alerts_per_1000_screened': float(alarm * 1000),
                         'true_alerts_per_1000_screened': float(se * pi * 1000),
                         'false_alerts_per_1000_screened': float(fpr * (1 - pi) * 1000)}
report['deployment_prevalence_sensitivity'] = {
    'basis': 'Bayes inversion of the wide Regime II operating point',
    'sensitivity': se, 'specificity': sp_, 'rows': rows}
print('\n=== PREVALENCE SENSITIVITY ===', flush=True)
for k, v in rows.items():
    print('  prevalence=%6.2f%%  PPV=%6.2f%%  alerts/1000=%6.1f'
          % (v['prevalence'] * 100, v['PPV'] * 100, v['alerts_per_1000_screened']),
          flush=True)

# ------------------------------------------------------- component ablation
print('\n=== COMPONENT ABLATION (wide representation) ===', flush=True)
Xa, Xb, Xc, nt, nw, nc = wide_space(False, 'masked')
sp = spans_for(nt, nw, nc)
abl = {}
CASES = [
    ('A1_single_expert_no_attention', dict(BEST, K=1), False,
     'Monolithic network, no attention'),
    ('A2_single_expert_attention', dict(BEST, K=1), True,
     'Monolithic network + feature attention'),
    ('A3_moe_no_attention', dict(BEST), False,
     'Dense MoE, no attention'),
    ('A4_full', dict(BEST), True,
     'Dense MoE + feature attention (reported)'),
]
for key, cfg, attn, label in CASES:
    pv, pt = ens(Xa, Xb, Xc, sp, cfg, use_attn=attn)
    thr, _ = V.best_f1_thr(pv, y_v)
    s, _ = V.score(y_te, pt, thr)
    abl[key] = dict(s, label=label, K=cfg['K'], attention=attn)
    print('  %-42s F1=%.4f R=%.4f P=%.4f' % (label, s['F1'], s['Recall'], s['Precision']),
          flush=True)
report['component_ablation'] = abl

with open(OUT, 'w', encoding='utf-8') as f:
    json.dump(report, f, indent=2)
print('\n[WROTE] %s' % OUT, flush=True)
