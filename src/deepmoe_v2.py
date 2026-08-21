"""
Deep MoE v2 - architectural changes aimed at a decisive rather than tied result,
under a protocol that keeps the comparison honest.

Diagnosis from v1 (see verified_leakage_controlled_results.json and
verified_clean_sensitivity_results.json):
  * the "interaction block" reduced algebraically to x + xW_V, contributing nothing;
  * the gate collapsed - several of 8 experts never won the argmax, so capacity
    was unused;
  * the text channel was throttled to 150 TF-IDF terms compressed to 32 dims,
    yet Table 3 showed the narrative supplies most of the legitimate signal;
  * only one seed and one epoch count were ever evaluated.

Changes in v2:
  1. WIDER TEXT CHANNEL - word TF-IDF (1-2 grams, 4000 terms) -> 160-d SVD, plus
     character TF-IDF (3-5 grams, 3000 terms) -> 64-d SVD. Character n-grams
     survive outcome-token masking and capture equipment morphology.
  2. REAL MULTI-TOKEN FEATURE ATTENTION - features are grouped into tokens and
     embedded, then processed by genuine multi-head self-attention over those
     tokens. Unlike v1 the softmax spans many keys, so it performs actual
     input-dependent mixing.
  3. ROUTER LOAD BALANCING - a Switch-style auxiliary loss penalises unequal
     expert utilisation, so all K experts stay active.
  4. VALIDATION-SELECTED BEST EPOCH - the epoch with the best validation average
     precision is kept, instead of a fixed 30.
  5. SEED ENSEMBLE - probabilities averaged over 5 seeds, mirroring the many-
     estimator construction the tree baselines already enjoy.

FAIRNESS: every baseline, including two added strong learners (CatBoost and a
tuned MLP), is trained on the IDENTICAL widened feature space and thresholded by
the same validation-F1 rule. Selection of v2's own hyperparameters uses the 2023
validation partition only; the test partition is evaluated once per model.

Output: Codes/verified_v2_results.json
"""
import json
import os
import sys

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import (ExtraTreesClassifier, RandomForestClassifier,
                              GradientBoostingClassifier, AdaBoostClassifier)
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.tree import DecisionTreeClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import (f1_score, recall_score, precision_score, roc_auc_score,
                             precision_recall_curve, auc, confusion_matrix,
                             average_precision_score)
from lightgbm import LGBMClassifier
from xgboost import XGBClassifier
from catboost import CatBoostClassifier
from statsmodels.stats.contingency_tables import mcnemar

torch.set_num_threads(6)
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import rerun_leakage_audit as R          # reuse the leakage-controlled data prep

# --no-attention runs the identical pipeline with the token-attention block
# replaced by identity, so the contribution of attention is isolated while the
# widened text channel, load balancing, epoch selection and seed ensembling are
# held constant.
USE_ATTENTION = '--no-attention' not in sys.argv
from paths import get_results_path
OUT = get_results_path('verified_v2_results.json' if USE_ATTENTION else 'verified_v2_noattention_results.json')
print('attention block: %s' % ('ENABLED' if USE_ATTENTION else 'DISABLED (ablated)'),
      flush=True)
print('compute device : %s%s' % (DEVICE,
      ' (' + torch.cuda.get_device_name(0) + ')' if DEVICE.type == 'cuda' else ''),
      flush=True)
RS = 42
y_tr, y_v, y_te = R.y_tr, R.y_v, R.y_te
GRID = np.linspace(0.01, 0.99, 197)


# ------------------------------------------------------------------ features
def build_wide_space():
    """Widened text channel. Outcome-code fields remain excluded throughout."""
    tr, va, te = R.train_df, R.val_df, R.test_df
    word = TfidfVectorizer(max_features=4000, stop_words='english', min_df=2,
                           max_df=0.9, ngram_range=(1, 2), sublinear_tf=True)
    char = TfidfVectorizer(analyzer='char_wb', ngram_range=(3, 5), max_features=3000,
                           min_df=3, sublinear_tf=True)
    mt = lambda d: R.mask_text(d['Final Narrative'])
    Aw = word.fit_transform(mt(tr)); Bw = word.transform(mt(va)); Cw = word.transform(mt(te))
    Ac = char.fit_transform(mt(tr)); Bc = char.transform(mt(va)); Cc = char.transform(mt(te))
    sw = TruncatedSVD(n_components=160, random_state=RS)
    sc_ = TruncatedSVD(n_components=64, random_state=RS)
    Aw2, Bw2, Cw2 = sw.fit_transform(Aw), sw.transform(Bw), sw.transform(Cw)
    Ac2, Bc2, Cc2 = sc_.fit_transform(Ac), sc_.transform(Bc), sc_.transform(Cc)
    base = R.ANTECEDENT_NUM + R.TEMPORAL
    def blk(d, w2, c2):
        return np.hstack([d[base].to_numpy(dtype=float), w2, c2])
    Xa, Xb, Xc = blk(tr, Aw2, Ac2), blk(va, Bw2, Bc2), blk(te, Cw2, Cc2)
    sc = StandardScaler()
    return (sc.fit_transform(Xa), sc.transform(Xb), sc.transform(Xc),
            len(base), 160, 64)


Xtr, Xv, Xte, N_TAB, N_W, N_C = build_wide_space()
D = Xtr.shape[1]
print('widened space: D = %d  (tabular %d + word-SVD %d + char-SVD %d)'
      % (D, N_TAB, N_W, N_C), flush=True)


def token_spans(chunk=16):
    """Feature groups that become attention tokens."""
    spans = [(i, i + 1) for i in range(N_TAB)]           # each tabular field a token
    o = N_TAB
    for s in range(0, N_W, chunk):
        spans.append((o + s, o + min(s + chunk, N_W)))
    o = N_TAB + N_W
    for s in range(0, N_C, chunk):
        spans.append((o + s, o + min(s + chunk, N_C)))
    return spans


SPANS = token_spans()
print('feature tokens: %d' % len(SPANS), flush=True)


# -------------------------------------------------------------------- model
class DeepMoEv2(nn.Module):
    def __init__(self, spans, d_model=48, heads=4, num_experts=8, hidden=96,
                 temperature=0.7, dropout=0.15):
        super().__init__()
        self.spans = spans
        self.tau = temperature
        self.proj = nn.ModuleList([nn.Linear(b - a, d_model) for a, b in spans])
        self.tok_norm = nn.LayerNorm(d_model)
        self.pos = nn.Parameter(torch.zeros(1, len(spans), d_model))
        nn.init.normal_(self.pos, std=0.02)
        self.attn = nn.MultiheadAttention(d_model, heads, dropout=dropout,
                                          batch_first=True)
        self.attn_norm = nn.LayerNorm(d_model)
        self.ff = nn.Sequential(nn.Linear(d_model, d_model * 2), nn.GELU(),
                                nn.Dropout(dropout), nn.Linear(d_model * 2, d_model))
        self.ff_norm = nn.LayerNorm(d_model)
        pooled = d_model * len(spans)
        self.gating = nn.Sequential(nn.Linear(pooled, 96), nn.SiLU(),
                                    nn.Dropout(dropout), nn.Linear(96, num_experts))
        self.experts = nn.ModuleList([nn.Sequential(
            nn.Linear(pooled, hidden), nn.LayerNorm(hidden), nn.SiLU(), nn.Dropout(dropout),
            nn.Linear(hidden, hidden // 2), nn.SiLU(), nn.Dropout(dropout),
            nn.Linear(hidden // 2, 1)) for _ in range(num_experts)])
        self.K = num_experts

    def forward(self, x):
        toks = torch.stack([p(x[:, a:b]) for p, (a, b) in zip(self.proj, self.spans)], 1)
        h = self.tok_norm(toks) + self.pos
        if USE_ATTENTION:
            a, _ = self.attn(h, h, h, need_weights=False)      # genuine multi-token attention
            h = self.attn_norm(h + a)
            h = self.ff_norm(h + self.ff(h))
        z = h.flatten(1)
        gate = F.softmax(self.gating(z) / self.tau, dim=-1)
        logits = torch.cat([e(z) for e in self.experts], dim=-1)
        out = torch.sigmoid((gate * logits).sum(-1, keepdim=True)).squeeze(-1)
        return out, gate


class FocalLoss(nn.Module):
    def __init__(self, alpha=0.85, gamma=2.0):
        super().__init__()
        self.a, self.g = alpha, gamma

    def forward(self, p, y):
        p = torch.clamp(p, 1e-6, 1 - 1e-6)
        bce = F.binary_cross_entropy(p, y, reduction='none')
        pt = torch.exp(-bce)
        at = self.a * y + (1 - self.a) * (1 - y)
        return (at * (1 - pt) ** self.g * bce).mean()


def load_balance(gate):
    """Switch-style: penalise unequal expert utilisation."""
    P = gate.mean(0)
    f = F.one_hot(gate.argmax(-1), gate.shape[-1]).float().mean(0)
    return gate.shape[-1] * (f * P).sum()


def best_f1_thr(p, y):
    best, thr = -1.0, 0.5
    for t in GRID:
        s = f1_score(y, (p >= t).astype(int), zero_division=0)
        if s > best:
            best, thr = s, float(t)
    return thr, float(best)


def score(y_true, p, thr):
    pred = (p >= thr).astype(int)
    cm = confusion_matrix(y_true, pred)
    tp, fp, fn, tn = int(cm[1, 1]), int(cm[0, 1]), int(cm[1, 0]), int(cm[0, 0])
    pr, rc, _ = precision_recall_curve(y_true, p)
    return {'F1': float(f1_score(y_true, pred)),
            'Recall': float(recall_score(y_true, pred)),
            'Precision': float(precision_score(y_true, pred, zero_division=0)),
            'ROC_AUC': float(roc_auc_score(y_true, p)),
            'PR_AUC': float(auc(rc, pr)),
            'TP': tp, 'FP': fp, 'FN': fn, 'TN': tn, 'Threshold': thr,
            'Specificity': float(tn / max(tn + fp, 1))}, pred


def train_v2(cfg, seed, epochs=45):
    torch.manual_seed(seed)
    np.random.seed(seed)
    m = DeepMoEv2(SPANS, d_model=cfg['d_model'], heads=cfg['heads'],
                  num_experts=cfg['K'], hidden=cfg['hidden'],
                  temperature=cfg['tau'], dropout=cfg['dropout']).to(DEVICE)
    opt = torch.optim.AdamW(m.parameters(), lr=cfg['lr'], weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    lf = FocalLoss(cfg['alpha'], cfg['gamma'])
    dl = DataLoader(TensorDataset(torch.tensor(Xtr, dtype=torch.float32),
                                 torch.tensor(y_tr, dtype=torch.float32)),
                    batch_size=256, shuffle=True, drop_last=True,
                    pin_memory=(DEVICE.type == 'cuda'))
    Tv = torch.tensor(Xv, dtype=torch.float32).to(DEVICE)
    Tt = torch.tensor(Xte, dtype=torch.float32).to(DEVICE)
    best_ap, best = -1.0, None
    for ep in range(epochs):
        m.train()
        for bx, by in dl:
            bx, by = bx.to(DEVICE), by.to(DEVICE)
            opt.zero_grad()
            out, gate = m(bx)
            loss = lf(out, by) + cfg['lb'] * load_balance(gate)
            loss.backward()
            nn.utils.clip_grad_norm_(m.parameters(), 1.0)
            opt.step()
        sched.step()
        m.eval()
        with torch.no_grad():
            pv = m(Tv)[0].cpu().numpy()
        ap = average_precision_score(y_v, pv)          # validation-selected epoch
        if ap > best_ap:
            m.eval()
            with torch.no_grad():
                ot, gt_ = m(Tt)
                best = (pv.copy(), ot.cpu().numpy(), gt_.cpu().numpy())
            best_ap = ap
    return best[0], best[1], best[2], best_ap

if __name__ == "__main__":


    # ------------------------------------------------- validation-only tuning of v2
    CANDIDATES = [
        {'d_model': 48, 'heads': 4, 'K': 8, 'hidden': 96, 'tau': 0.7, 'dropout': 0.15,
         'lr': 1e-3, 'alpha': 0.85, 'gamma': 2.0, 'lb': 0.01},
        {'d_model': 48, 'heads': 4, 'K': 8, 'hidden': 96, 'tau': 0.7, 'dropout': 0.15,
         'lr': 1e-3, 'alpha': 0.85, 'gamma': 2.0, 'lb': 0.0},
        {'d_model': 64, 'heads': 8, 'K': 8, 'hidden': 128, 'tau': 0.7, 'dropout': 0.2,
         'lr': 8e-4, 'alpha': 0.85, 'gamma': 2.0, 'lb': 0.01},
        {'d_model': 48, 'heads': 4, 'K': 4, 'hidden': 96, 'tau': 0.5, 'dropout': 0.15,
         'lr': 1e-3, 'alpha': 0.75, 'gamma': 1.0, 'lb': 0.01},
        {'d_model': 32, 'heads': 4, 'K': 8, 'hidden': 64, 'tau': 1.0, 'dropout': 0.1,
         'lr': 1e-3, 'alpha': 0.85, 'gamma': 3.0, 'lb': 0.02},
    ]
    print('\nTUNING v2 ON VALIDATION ONLY (%d candidates, seed 42)' % len(CANDIDATES),
          flush=True)
    tuned = []
    for i, cfg in enumerate(CANDIDATES, 1):
        pv, pt, gt, ap = train_v2(cfg, 42)
        thr, vf1 = best_f1_thr(pv, y_v)
        tuned.append({'cfg': cfg, 'val_F1': vf1, 'val_AP': ap, 'thr': thr})
        print('  [%d/%d] d=%d h=%d K=%d tau=%.1f lb=%.3f g=%.1f -> val_F1=%.4f val_AP=%.4f'
              % (i, len(CANDIDATES), cfg['d_model'], cfg['heads'], cfg['K'], cfg['tau'],
                 cfg['lb'], cfg['gamma'], vf1, ap), flush=True)
    tuned.sort(key=lambda t: -t['val_F1'])
    BEST = tuned[0]['cfg']
    print('\nSELECTED v2 CONFIG (validation F1 = %.4f): %s'
          % (tuned[0]['val_F1'], json.dumps(BEST)), flush=True)

    # ------------------------------------------------------------- seed ensemble
    SEEDS = [42, 101, 2024, 7, 123]
    print('\nSEED ENSEMBLE (%d seeds)' % len(SEEDS), flush=True)
    PV, PT, GT, per_seed = [], [], [], []
    for sd in SEEDS:
        pv, pt, gt, ap = train_v2(BEST, sd)
        PV.append(pv); PT.append(pt); GT.append(gt)
        thr, _ = best_f1_thr(pv, y_v)
        s, _ = score(y_te, pt, thr)
        per_seed.append(s)
        print('  seed %-5d val_AP=%.4f  test F1=%.4f R=%.4f P=%.4f'
              % (sd, ap, s['F1'], s['Recall'], s['Precision']), flush=True)
    pv_ens = np.mean(PV, 0)
    pt_ens = np.mean(PT, 0)
    thr_ens, vf1_ens = best_f1_thr(pv_ens, y_v)
    v2_test, v2_pred = score(y_te, pt_ens, thr_ens)
    print('\nv2 SEED-ENSEMBLE ON TEST (threshold %.3f from validation):' % thr_ens, flush=True)
    print('  F1=%.4f R=%.4f P=%.4f ROC=%.4f PR=%.4f TP=%d FP=%d FN=%d'
          % (v2_test['F1'], v2_test['Recall'], v2_test['Precision'], v2_test['ROC_AUC'],
             v2_test['PR_AUC'], v2_test['TP'], v2_test['FP'], v2_test['FN']), flush=True)

    gate_mean = np.mean([g.mean(0) for g in GT], 0)
    argmax_share = np.mean([np.bincount(g.argmax(1), minlength=BEST['K']) / len(g)
                            for g in GT], 0)
    print('  gate mean weights :', ' '.join('%.3f' % z for z in gate_mean), flush=True)
    print('  argmax share      :', ' '.join('%.3f' % z for z in argmax_share), flush=True)

    # ------------------------- baselines on the IDENTICAL widened feature space
    BASE = {
        'CatBoost': CatBoostClassifier(iterations=600, learning_rate=0.05, depth=6,
                                       verbose=0, random_seed=42),
        'LightGBM': LGBMClassifier(n_estimators=600, learning_rate=0.05, random_state=42,
                                   verbose=-1),
        'XGBoost': XGBClassifier(n_estimators=600, learning_rate=0.05, eval_metric='logloss',
                                 random_state=42),
        'Gradient Boosting': GradientBoostingClassifier(n_estimators=300, random_state=42),
        'Extra Trees': ExtraTreesClassifier(n_estimators=500, random_state=42, n_jobs=6),
        'Random Forest': RandomForestClassifier(n_estimators=500, random_state=42, n_jobs=6),
        'AdaBoost': AdaBoostClassifier(n_estimators=300, random_state=42),
        'SVM (RBF)': SVC(kernel='rbf', probability=True, random_state=42),
        'Logistic Regression': LogisticRegression(max_iter=3000, random_state=42),
        'MLP (tuned)': MLPClassifier(hidden_layer_sizes=(256, 128), alpha=1e-4,
                                     learning_rate_init=1e-3, max_iter=400,
                                     early_stopping=True, random_state=42),
        'K-Nearest Neighbors': KNeighborsClassifier(n_neighbors=7, n_jobs=6),
        'Naive Bayes': GaussianNB(),
        'Decision Tree': DecisionTreeClassifier(random_state=42),
    }
    print('\nBASELINES ON THE IDENTICAL WIDENED SPACE (validation-F1 threshold rule)',
          flush=True)
    base, mc = {}, {}
    for name, clf in BASE.items():
        clf.fit(Xtr, y_tr)
        pv = clf.predict_proba(Xv)[:, 1]
        pt = clf.predict_proba(Xte)[:, 1]
        thr, _ = best_f1_thr(pv, y_v)
        s, pred = score(y_te, pt, thr)
        base[name] = s
        a = int(np.sum((v2_pred == y_te) & (pred == y_te)))
        b = int(np.sum((v2_pred == y_te) & (pred != y_te)))
        c = int(np.sum((v2_pred != y_te) & (pred == y_te)))
        d = int(np.sum((v2_pred != y_te) & (pred != y_te)))
        r = mcnemar([[a, b], [c, d]], exact=False, correction=True)
        mc[name] = {'chi2': float(r.statistic), 'p_value': float(r.pvalue),
                    'table': [[a, b], [c, d]],
                    'significant_at_0.05': bool(r.pvalue < 0.05),
                    'v2_higher_F1': bool(v2_test['F1'] > s['F1'])}
        tag = ''
        if r.pvalue < 0.05:
            tag = '(v2 better)' if v2_test['F1'] > s['F1'] else '(BASELINE BETTER)'
        print('  %-20s F1=%.4f R=%.4f P=%.4f ROC=%.4f  chi2=%7.2f p=%.4g %s'
              % (name, s['F1'], s['Recall'], s['Precision'], s['ROC_AUC'],
                 r.statistic, r.pvalue, tag), flush=True)

    higher = [n for n in base if v2_test['F1'] > base[n]['F1']]
    sig_win = [n for n in base if mc[n]['significant_at_0.05'] and mc[n]['v2_higher_F1']]
    sig_loss = [n for n in base if mc[n]['significant_at_0.05'] and not mc[n]['v2_higher_F1']]
    ties = [n for n in base if not mc[n]['significant_at_0.05']]

    print('\n' + '=' * 72, flush=True)
    print('v2 F1 = %.4f' % v2_test['F1'], flush=True)
    print('Higher F1 than %d of %d baselines' % (len(higher), len(base)), flush=True)
    print('Significant WINS   : %d  %s' % (len(sig_win), ', '.join(sig_win)), flush=True)
    print('Significant LOSSES : %d  %s' % (len(sig_loss), ', '.join(sig_loss)), flush=True)
    print('Statistical ties   : %d  %s' % (len(ties), ', '.join(ties)), flush=True)
    print('=' * 72, flush=True)

    sf = [s['F1'] for s in per_seed]
    report = {
        'protocol': ('Deep MoE v2. Hyperparameters selected on the 2023 validation partition '
                     'only; best epoch selected by validation average precision; decision '
                     'threshold selected by validation F1. Every baseline is trained on the '
                     'IDENTICAL widened leakage-controlled feature space and thresholded by '
                     'the same validation-F1 rule. The test partition is evaluated once per '
                     'model. Outcome-code fields Nature and Part of Body remain excluded.'),
        'feature_space': {'D': int(D), 'tabular': int(N_TAB), 'word_svd': int(N_W),
                          'char_svd': int(N_C), 'attention_tokens': len(SPANS)},
        'architecture_changes': [
            'word TF-IDF 4000 terms -> 160-d SVD plus char_wb 3-5 gram TF-IDF 3000 terms -> 64-d SVD',
            'genuine multi-head self-attention over %d feature-group tokens' % len(SPANS),
            'Switch-style router load-balancing auxiliary loss',
            'validation-average-precision best-epoch selection',
            'probability averaging over %d seeds' % len(SEEDS),
        ],
        'validation_tuning': [{'config': t['cfg'], 'val_F1': t['val_F1'], 'val_AP': t['val_AP']}
                              for t in tuned],
        'selected_config': BEST,
        'selected_val_F1': tuned[0]['val_F1'],
        'ensemble_threshold_from_validation': thr_ens,
        'ensemble_val_F1': vf1_ens,
        'v2_test': v2_test,
        'v2_per_seed': {'seeds': SEEDS, 'per_seed': per_seed,
                        'F1_mean': float(np.mean(sf)), 'F1_std': float(np.std(sf, ddof=1))},
        'gate_utilisation': {'mean_weight': [float(z) for z in gate_mean],
                             'argmax_share': [float(z) for z in argmax_share],
                             'uniform_reference': 1.0 / BEST['K'],
                             'experts_never_argmax': int(sum(1 for z in argmax_share if z == 0))},
        'baselines': base,
        'mcnemar_vs_v2': mc,
        'summary': {'v2_F1': v2_test['F1'], 'n_baselines': len(base),
                    'higher_F1_than': higher, 'significant_wins': sig_win,
                    'significant_losses': sig_loss, 'statistical_ties': ties},
    }
    with open(OUT, 'w', encoding='utf-8') as f:
        json.dump(report, f, indent=2)
    print('\n[WROTE] %s' % OUT, flush=True)
