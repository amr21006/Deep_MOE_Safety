from paths import get_data_path, get_results_path
"""
Validation-selected architecture sweep, and a fairness-matched baseline rerun.

Motivation: the clean-space sensitivity tables show several configurations
scoring above the "full proposed model" on the TEST partition (K=4, tau=0.2,
cross-entropy without the interaction block). Selecting any of them on that
basis would be test-set selection. This script instead:

  1. sweeps the architecture and selects one configuration by VALIDATION F1
     (2023), with the operating threshold also chosen on validation;
  2. evaluates the single selected configuration on the 2024-2025 test
     partition exactly once;
  3. re-runs all eleven baselines under the identical validation-F1 threshold
     rule, so the comparison is not advantaged by the change of criterion;
  4. reports paired McNemar tests against the selected model.

Output: Codes/verified_validation_selected_results.json
"""
import itertools
import json
import os
import sys

import numpy as np
import torch
from sklearn.metrics import (f1_score, recall_score, precision_score, roc_auc_score,
                             precision_recall_curve, auc, confusion_matrix)
from statsmodels.stats.contingency_tables import mcnemar

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import rerun_leakage_audit as R

OUT = get_results_path('verified_validation_selected_results.json')
Xtr, Xv, Xte, D = R.make_space(False, 'masked')
y_tr, y_v, y_te = R.y_tr, R.y_v, R.y_te
print('clean Regime II space: D = %d' % D, flush=True)

GRID = np.linspace(0.01, 0.99, 100)


def best_f1_threshold(p, y):
    """Threshold maximising F1 on the supplied (validation) split."""
    best, thr = -1.0, 0.5
    for t in GRID:
        f = f1_score(y, (p >= t).astype(int), zero_division=0)
        if f > best:
            best, thr = f, float(t)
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


def fit_moe(cfg, seed=42):
    """Train one configuration; return validation and test probabilities."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    from torch.utils.data import DataLoader, TensorDataset
    import torch.nn as nn
    m = R.DeepMoE(D, num_experts=cfg['K'], temperature=cfg['tau'],
                  use_attention=cfg['interaction'], topk=cfg['topk'])
    opt = torch.optim.AdamW(m.parameters(), lr=1e-3, weight_decay=1e-4)
    lf = nn.BCELoss() if cfg['loss'] == 'bce' else R.FocalLoss(cfg['alpha'], cfg['gamma'])
    dl = DataLoader(TensorDataset(torch.tensor(Xtr, dtype=torch.float32),
                                  torch.tensor(y_tr, dtype=torch.float32)),
                    batch_size=256, shuffle=True)
    for _ in range(30):
        m.train()
        for bx, by in dl:
            opt.zero_grad()
            lf(m(bx), by).backward()
            opt.step()
    m.eval()
    with torch.no_grad():
        pv = m(torch.tensor(Xv, dtype=torch.float32)).numpy()
        pt = m(torch.tensor(Xte, dtype=torch.float32)).numpy()
    return pv, pt


# ------------------------------------------------------------------ the sweep
LOSSES = [{'loss': 'bce', 'gamma': None, 'alpha': None},
          {'loss': 'focal', 'gamma': 3.0, 'alpha': 0.85},
          {'loss': 'focal', 'gamma': 2.0, 'alpha': 0.85}]
configs = []
for K, tau, ls, inter in itertools.product([2, 4, 6, 8], [0.2, 0.7, 1.0], LOSSES,
                                           [True, False]):
    configs.append({'K': K, 'tau': tau, 'interaction': inter, 'topk': None, **ls})

print('sweeping %d configurations; selection on 2023 validation F1\n' % len(configs),
      flush=True)
trials = []
for i, cfg in enumerate(configs, 1):
    pv, pt = fit_moe(cfg)
    thr, vf1 = best_f1_threshold(pv, y_v)
    trials.append({'config': cfg, 'val_F1': vf1, 'val_threshold': thr,
                   '_pv': pv, '_pt': pt})
    print('  [%2d/%d] K=%-2d tau=%.1f %-14s inter=%-5s  val_F1=%.4f (thr %.3f)'
          % (i, len(configs), cfg['K'], cfg['tau'],
             cfg['loss'] if cfg['loss'] == 'bce' else 'focal g%.0f a%.2f' % (cfg['gamma'], cfg['alpha']),
             cfg['interaction'], vf1, thr), flush=True)

trials.sort(key=lambda t: -t['val_F1'])
winner = trials[0]
print('\nSELECTED on validation: %s  val_F1=%.4f'
      % (json.dumps(winner['config']), winner['val_F1']), flush=True)

# refine routing sparsity for the selected configuration, still on validation
for k in [1, 2]:
    cfg = dict(winner['config']); cfg['topk'] = k
    pv, pt = fit_moe(cfg)
    thr, vf1 = best_f1_threshold(pv, y_v)
    print('  topk=%d  val_F1=%.4f' % (k, vf1), flush=True)
    if vf1 > winner['val_F1']:
        winner = {'config': cfg, 'val_F1': vf1, 'val_threshold': thr, '_pv': pv, '_pt': pt}
        print('  -> topk=%d selected' % k, flush=True)

sel_test, sel_pred = score(y_te, winner['_pt'], winner['val_threshold'])
print('\nSELECTED MODEL ON TEST (single evaluation):', flush=True)
print('  F1=%.4f R=%.4f P=%.4f ROC=%.4f PR=%.4f TP=%d FP=%d'
      % (sel_test['F1'], sel_test['Recall'], sel_test['Precision'],
         sel_test['ROC_AUC'], sel_test['PR_AUC'], sel_test['TP'], sel_test['FP']),
      flush=True)

# ------------------------------------- multi-seed check of the selected config
print('\nMULTI-SEED CHECK OF SELECTED CONFIG', flush=True)
seed_rows = []
for sd in [42, 101, 2024, 7, 123]:
    pv, pt = fit_moe(winner['config'], seed=sd)
    thr, _ = best_f1_threshold(pv, y_v)
    s, _ = score(y_te, pt, thr)
    seed_rows.append(s)
    print('  seed %-5d F1=%.4f R=%.4f P=%.4f' % (sd, s['F1'], s['Recall'], s['Precision']),
          flush=True)
sf = [s['F1'] for s in seed_rows]

# --------------------------- baselines under the identical validation-F1 rule
print('\nBASELINES UNDER THE SAME VALIDATION-F1 THRESHOLD RULE', flush=True)
base, mc = {}, {}
for name, clf in R.make_baselines().items():
    clf.fit(Xtr, y_tr)
    pv = clf.predict_proba(Xv)[:, 1]
    pt = clf.predict_proba(Xte)[:, 1]
    thr, _ = best_f1_threshold(pv, y_v)
    s, pred = score(y_te, pt, thr)
    base[name] = s
    a = int(np.sum((sel_pred == y_te) & (pred == y_te)))
    b = int(np.sum((sel_pred == y_te) & (pred != y_te)))
    c = int(np.sum((sel_pred != y_te) & (pred == y_te)))
    d = int(np.sum((sel_pred != y_te) & (pred != y_te)))
    r = mcnemar([[a, b], [c, d]], exact=False, correction=True)
    mc[name] = {'chi2': float(r.statistic), 'p_value': float(r.pvalue),
                'table': [[a, b], [c, d]],
                'significant_at_0.05': bool(r.pvalue < 0.05),
                'selected_model_better': bool(sel_test['F1'] > s['F1'])}
    print('  %-20s F1=%.4f R=%.4f P=%.4f  chi2=%7.2f p=%.4g %s'
          % (name, s['F1'], s['Recall'], s['Precision'], r.statistic, r.pvalue,
             '' if r.pvalue >= 0.05 else ('(MoE better)' if sel_test['F1'] > s['F1']
                                          else '(baseline better)')), flush=True)

beat = [n for n in base if sel_test['F1'] > base[n]['F1']]
sig = [n for n in base if mc[n]['significant_at_0.05']]
print('\nSelected model attains a higher F1 than %d of %d baselines.' % (len(beat), len(base)),
      flush=True)
print('Significant differences at alpha=0.05: %d of %d.' % (len(sig), len(base)), flush=True)

report = {
    'protocol': ('Architecture selected by 2023 validation F1 over %d configurations; the '
                 'operating threshold is also chosen on validation. The selected '
                 'configuration is evaluated on the 2024-2025 test partition once. All '
                 'eleven baselines are re-thresholded under the identical validation-F1 '
                 'rule so the change of criterion does not advantage the proposed model.'
                 % len(configs)),
    'feature_dimension': D,
    'n_configurations': len(configs),
    'selected_config': winner['config'],
    'selected_val_F1': winner['val_F1'],
    'selected_val_threshold': winner['val_threshold'],
    'selected_test': sel_test,
    'selected_multi_seed': {'seeds': [42, 101, 2024, 7, 123],
                            'per_seed': seed_rows,
                            'F1_mean': float(np.mean(sf)),
                            'F1_std': float(np.std(sf, ddof=1))},
    'validation_leaderboard': [{'config': t['config'], 'val_F1': t['val_F1'],
                                'val_threshold': t['val_threshold']} for t in trials],
    'baselines_validation_F1_rule': base,
    'mcnemar_vs_selected': mc,
    'summary': {'baselines_with_lower_F1': beat,
                'baselines_significantly_different': sig},
}
with open(OUT, 'w', encoding='utf-8') as f:
    json.dump(report, f, indent=2)
print('\n[WROTE] %s' % OUT, flush=True)
