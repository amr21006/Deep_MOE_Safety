from paths import get_data_path, get_results_path
"""
Clean-space (leakage-controlled) sensitivity analyses and expanding-window
temporal cross-validation.

The previously reported sensitivity tables (S3, S6-S9) were computed in the
feature space that still contained the `Nature` and `Part of Body` outcome
codes, so their conclusions do not transfer. This script recomputes them in the
Regime II leakage-free space.

Output: Codes/verified_clean_sensitivity_results.json
"""
import json
import os
import sys

import numpy as np
import torch
from sklearn.metrics import confusion_matrix

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import rerun_leakage_audit as R  # identical preprocessing and model definitions

OUT = get_results_path('verified_clean_sensitivity_results.json')
report = {'space': 'Regime II leakage-controlled (Nature and Part of Body excluded)'}

Xtr, Xv, Xte, D = R.make_space(False, 'masked')
report['feature_dimension'] = D
print('clean Regime II space: D = %d' % D, flush=True)


def brief(s):
    return {k: s[k] for k in ('F1', 'Recall', 'Precision', 'ROC_AUC', 'PR_AUC',
                              'TP', 'FP', 'FN', 'TN', 'Threshold', 'Specificity')}


# ---------------------------------------------------------- expert count
print('\n=== EXPERT COUNT (K) ===', flush=True)
ks = {}
for K in [2, 4, 6, 8, 10, 12]:
    s, _, _ = R.run_moe(Xtr, Xv, Xte, seed=42, num_experts=K)
    # parameter count for the same configuration
    m = R.DeepMoE(D, num_experts=K)
    s['parameters'] = int(sum(p.numel() for p in m.parameters()))
    ks['K_%d' % K] = brief(s) | {'parameters': s['parameters']}
    print('  K=%-3d F1=%.4f R=%.4f P=%.4f ROC=%.4f params=%s'
          % (K, s['F1'], s['Recall'], s['Precision'], s['ROC_AUC'],
             format(s['parameters'], ',')), flush=True)
report['expert_count'] = ks

# ---------------------------------------------------------- gate temperature
print('\n=== GATE TEMPERATURE (tau) ===', flush=True)
taus = {}
for t in [0.2, 0.5, 0.7, 1.0, 1.5, 2.0]:
    s, _, _ = R.run_moe(Xtr, Xv, Xte, seed=42, temperature=t)
    taus['tau_%.1f' % t] = brief(s)
    print('  tau=%.1f F1=%.4f R=%.4f P=%.4f ROC=%.4f'
          % (t, s['F1'], s['Recall'], s['Precision'], s['ROC_AUC']), flush=True)
report['gate_temperature'] = taus

# ---------------------------------------------------------- routing sparsity
print('\n=== ROUTING SPARSITY ===', flush=True)
sp = {}
for label, k in [('top_1', 1), ('top_2', 2), ('top_4', 4), ('dense_all_8', None)]:
    s, _, _ = R.run_moe(Xtr, Xv, Xte, seed=42, topk=k)
    sp[label] = brief(s)
    print('  %-12s F1=%.4f R=%.4f P=%.4f ROC=%.4f'
          % (label, s['F1'], s['Recall'], s['Precision'], s['ROC_AUC']), flush=True)
report['routing_sparsity'] = sp

# ---------------------------------------------------------- focal loss grid
print('\n=== FOCAL LOSS GRID (gamma x alpha) ===', flush=True)
fg = {}
for g in [0.0, 1.0, 2.0, 3.0, 4.0]:
    for a in [0.5, 0.75, 0.85]:
        s, _, _ = R.run_moe(Xtr, Xv, Xte, seed=42, gamma=g, alpha=a)
        fg['gamma_%.1f_alpha_%.2f' % (g, a)] = brief(s)
        print('  gamma=%.1f alpha=%.2f  F1=%.4f R=%.4f P=%.4f'
              % (g, a, s['F1'], s['Recall'], s['Precision']), flush=True)
report['focal_loss_grid'] = fg

# ---------------------------------------------------------- interaction block
print('\n=== INTERACTION BLOCK ===', flush=True)
ib = {}
for label, use in [('with_interaction_block', True), ('without_interaction_block', False)]:
    s, _, _ = R.run_moe(Xtr, Xv, Xte, seed=42, use_attention=use)
    ib[label] = brief(s)
    print('  %-28s F1=%.4f R=%.4f P=%.4f' % (label, s['F1'], s['Recall'], s['Precision']),
          flush=True)
report['interaction_block'] = ib

# ---------------------------------------------------------- random-split contrast
print('\n=== RANDOM STRATIFIED SPLIT CONTRAST ===', flush=True)
from sklearn.model_selection import train_test_split
Xall = np.vstack([Xtr, Xv, Xte])
yall = np.concatenate([R.y_tr, R.y_v, R.y_te])
Xa, Xtmp, ya, ytmp = train_test_split(Xall, yall, test_size=0.20, random_state=42,
                                      stratify=yall)
Xb, Xc, yb, yc = train_test_split(Xtmp, ytmp, test_size=0.50, random_state=42,
                                  stratify=ytmp)
_ytr, _yv, _yte = R.y_tr, R.y_v, R.y_te
R.y_tr, R.y_v, R.y_te = ya, yb, yc
s, _, _ = R.run_moe(Xa, Xb, Xc, seed=42)
report['random_split_contrast'] = brief(s) | {
    'note': ('Same clean Regime II features, but partitions drawn by stratified random '
             'sampling instead of calendar time. Quantifies how much a cross-sectional '
             'design would overstate prospective performance.'),
    'test_N': int(len(yc)), 'test_positives': int(yc.sum())}
print('  random split  F1=%.4f R=%.4f P=%.4f ROC=%.4f  (N=%d, pos=%d)'
      % (s['F1'], s['Recall'], s['Precision'], s['ROC_AUC'], len(yc), yc.sum()), flush=True)
R.y_tr, R.y_v, R.y_te = _ytr, _yv, _yte

# ---------------------------------------------------------- expanding-window CV
print('\n=== EXPANDING-WINDOW TEMPORAL CV (clean space) ===', flush=True)
FOLDS = [(2015, 2017, 2018, [2019]),
         (2015, 2018, 2019, [2020]),
         (2015, 2019, 2020, [2021]),
         (2015, 2020, 2021, [2022]),
         (2015, 2021, 2022, [2023]),
         (2015, 2022, 2023, [2024, 2025])]
cv = {}
for (y0, y1, yval, ytest) in FOLDS:
    tr = R.df[(R.df.Year >= y0) & (R.df.Year <= y1)]
    va = R.df[R.df.Year == yval]
    te = R.df[R.df.Year.isin(ytest)]
    if len(te) == 0 or te.y.sum() == 0:
        continue
    # rebuild the clean feature space for this fold, fitting only on fold-train
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.decomposition import TruncatedSVD
    from sklearn.preprocessing import StandardScaler
    import pandas as pd
    tf = TfidfVectorizer(max_features=150, stop_words='english', min_df=3,
                         max_df=0.85, ngram_range=(1, 3), sublinear_tf=True)
    A = tf.fit_transform(R.mask_text(tr['Final Narrative']))
    B = tf.transform(R.mask_text(va['Final Narrative']))
    C = tf.transform(R.mask_text(te['Final Narrative']))
    sv = TruncatedSVD(n_components=32, random_state=42)
    cols = ['narr_%d' % i for i in range(32)]
    base = R.ANTECEDENT_NUM + R.TEMPORAL
    med = tr[R.ANTECEDENT_NUM].median()
    def blk(d, T):
        b = d[base].copy()
        for c in R.ANTECEDENT_NUM:
            b[c] = b[c].fillna(med[c])
        return pd.concat([b.reset_index(drop=True),
                          pd.DataFrame(T, columns=cols)], axis=1)
    FA = blk(tr, sv.fit_transform(A)); FB = blk(va, sv.transform(B)); FC = blk(te, sv.transform(C))
    sc = StandardScaler()
    XA, XB, XC = sc.fit_transform(FA), sc.transform(FB), sc.transform(FC)
    R.y_tr, R.y_v, R.y_te = tr.y.values, va.y.values, te.y.values
    s, _, _ = R.run_moe(XA, XB, XC, seed=42)
    key = 'train_%d_%d__val_%d__test_%s' % (y0, y1, yval, '_'.join(map(str, ytest)))
    cv[key] = brief(s) | {'test_N': int(len(te)), 'test_positives': int(te.y.sum()),
                          'test_prevalence': float(te.y.mean())}
    print('  %-40s F1=%.4f R=%.4f P=%.4f ROC=%.4f (N=%d, pos=%d)'
          % (key, s['F1'], s['Recall'], s['Precision'], s['ROC_AUC'],
             len(te), te.y.sum()), flush=True)
R.y_tr, R.y_v, R.y_te = _ytr, _yv, _yte
f1s = [v['F1'] for v in cv.values()]
rcs = [v['Recall'] for v in cv.values()]
report['temporal_cv'] = {'folds': cv, 'n_folds': len(cv),
                         'F1_mean': float(np.mean(f1s)), 'F1_std': float(np.std(f1s, ddof=1)),
                         'Recall_mean': float(np.mean(rcs)),
                         'Recall_std': float(np.std(rcs, ddof=1)),
                         'note': ('Strictly non-overlapping: each fold validates on the year '
                                  'immediately after its training window and tests on the '
                                  'following year.')}
print('  MEAN F1 = %.4f +/- %.4f over %d folds'
      % (report['temporal_cv']['F1_mean'], report['temporal_cv']['F1_std'], len(cv)), flush=True)

# ---------------------------------------------------------- gate attribution
print('\n=== GATE WEIGHT DISTRIBUTION (clean model) ===', flush=True)
torch.manual_seed(42); np.random.seed(42)
m = R.DeepMoE(D, num_experts=8)
opt = torch.optim.AdamW(m.parameters(), lr=1e-3, weight_decay=1e-4)
lf = R.FocalLoss(0.85, 3.0)
from torch.utils.data import DataLoader, TensorDataset
dl = DataLoader(TensorDataset(torch.tensor(Xtr, dtype=torch.float32),
                              torch.tensor(R.y_tr, dtype=torch.float32)),
                batch_size=256, shuffle=True)
for _ in range(30):
    m.train()
    for bx, by in dl:
        opt.zero_grad(); lf(m(bx), by).backward(); opt.step()
m.eval()
with torch.no_grad():
    x = torch.tensor(Xte, dtype=torch.float32)
    q, k, v = m.q(x).unsqueeze(1), m.k(x).unsqueeze(1), m.v(x).unsqueeze(1)
    import torch.nn.functional as F
    attn = F.softmax(torch.bmm(q, k.transpose(1, 2)) / m.scale, dim=-1)
    xf = x + torch.bmm(attn, v).squeeze(1)
    W = F.softmax(m.gating(xf) / m.tau, dim=-1).numpy()
pos = W[R.y_te == 1]
report['gate_attribution'] = {
    'mean_weight_all_test': [float(z) for z in W.mean(0)],
    'mean_weight_positive_cases': [float(z) for z in pos.mean(0)],
    'argmax_share_positive_cases': [float((pos.argmax(1) == i).mean()) for i in range(8)],
    'max_mean_weight': float(pos.mean(0).max()),
    'min_mean_weight': float(pos.mean(0).min()),
    'uniform_reference': 0.125,
    'note': ('Softmax gate weights over all 8 experts for the 2024-2025 test partition. '
             'Reported as a routing diagnostic; no expert-to-hazard correspondence is claimed.')}
print('  mean gate weight on positives:',
      ' '.join('%.3f' % z for z in pos.mean(0)), flush=True)
print('  argmax share on positives    :',
      ' '.join('%.3f' % z for z in report['gate_attribution']['argmax_share_positive_cases']),
      flush=True)

with open(OUT, 'w', encoding='utf-8') as f:
    json.dump(report, f, indent=2)
print('\n[WROTE] %s' % OUT, flush=True)
