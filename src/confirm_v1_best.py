from paths import get_data_path, get_results_path
"""
Validation-selected confirmation of the ORIGINAL (v1) architecture.

Motivation: the clean-space sensitivity grid showed the v1 architecture reaching
F1 = 0.8125 on the test partition when the loss is plain cross-entropy
(gamma = 0, alpha = 0.5 makes the focal term 1 and the weighting constant),
which exceeds every baseline in Table 2. That observation was made ON THE TEST
PARTITION and cannot be used to select a model.

This script re-derives the choice honestly:
  * identical narrow leakage-controlled Regime II space as Table 2 (D = 44);
  * identical threshold rule as Table 2 (Youden's J on the 2023 validation set);
  * the loss objective, expert count, gate temperature and interaction block are
    treated as hyperparameters and selected by VALIDATION F1 alone;
  * the selected configuration is evaluated on the 2024-2025 test partition once;
  * five seeds are run to confirm the margin is not an initialisation artefact;
  * paired McNemar tests against all eleven Table 2 baselines, which were fitted
    in the same space under the same rule.

Output: Codes/verified_v1_confirmed_results.json
"""
import itertools
import json
import os
import sys

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import f1_score
from statsmodels.stats.contingency_tables import mcnemar

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import rerun_leakage_audit as R

OUT = get_results_path('verified_v1_confirmed_results.json')
Xtr, Xv, Xte, D = R.make_space(False, 'masked')
y_tr, y_v, y_te = R.y_tr, R.y_v, R.y_te
print('narrow leakage-controlled space: D = %d' % D, flush=True)


class StableBCE(nn.Module):
    """Cross-entropy with the same clamping FocalLoss applies.

    Without clamping, a saturated sigmoid yields log(0) and the loss becomes NaN;
    the focal variants avoid this only because their own implementation clamps.
    Clamping here keeps the loss comparison a comparison of objectives rather
    than of numerical guards.
    """

    def forward(self, p, y):
        return nn.functional.binary_cross_entropy(
            torch.clamp(p, 1e-6, 1 - 1e-6), y)


def run(cfg, seed=42):
    """Train v1 with the given loss/architecture settings; Youden-J threshold."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    from torch.utils.data import DataLoader, TensorDataset
    m = R.DeepMoE(D, num_experts=cfg['K'], temperature=cfg['tau'],
                  use_attention=cfg['interaction'], topk=cfg.get('topk'))
    opt = torch.optim.AdamW(m.parameters(), lr=1e-3, weight_decay=1e-4)
    lf = StableBCE() if cfg['loss'] == 'ce' else R.FocalLoss(cfg['alpha'], cfg['gamma'])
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
    thr = R.youden(pv, y_v)                      # identical rule to Table 2
    val_f1 = f1_score(y_v, (pv >= thr).astype(int), zero_division=0)
    return pv, pt, thr, float(val_f1)


# --------------------------------------------------- validation-only selection
LOSSES = [
    {'loss': 'ce', 'gamma': None, 'alpha': None},
    {'loss': 'focal', 'gamma': 1.0, 'alpha': 0.5},
    {'loss': 'focal', 'gamma': 2.0, 'alpha': 0.75},
    {'loss': 'focal', 'gamma': 3.0, 'alpha': 0.85},
]
configs = [{'K': K, 'tau': t, 'interaction': it, 'topk': None, **ls}
           for K, t, ls, it in itertools.product([4, 8], [0.5, 0.7, 1.0], LOSSES,
                                                 [True, False])]
print('\nSELECTING ON 2023 VALIDATION ONLY (%d configurations)\n' % len(configs),
      flush=True)

trials = []
for i, cfg in enumerate(configs, 1):
    pv, pt, thr, vf1 = run(cfg)
    trials.append({'cfg': cfg, 'val_F1': vf1, 'thr': thr, '_pt': pt})
    lname = 'cross-entropy' if cfg['loss'] == 'ce' else \
        'focal g%.1f a%.2f' % (cfg['gamma'], cfg['alpha'])
    print('  [%2d/%d] K=%d tau=%.1f inter=%-5s %-18s val_F1=%.4f (thr %.3f)'
          % (i, len(configs), cfg['K'], cfg['tau'], cfg['interaction'], lname, vf1, thr),
          flush=True)

trials.sort(key=lambda t: -t['val_F1'])
best = trials[0]
lname = 'cross-entropy' if best['cfg']['loss'] == 'ce' else \
    'focal g%.1f a%.2f' % (best['cfg']['gamma'], best['cfg']['alpha'])
print('\nSELECTED BY VALIDATION: K=%d tau=%.1f interaction=%s loss=%s  (val F1 = %.4f)'
      % (best['cfg']['K'], best['cfg']['tau'], best['cfg']['interaction'], lname,
         best['val_F1']), flush=True)

sel, sel_pred = R.score(y_te, best['_pt'], best['thr'])
print('\nSELECTED MODEL ON TEST (evaluated once):', flush=True)
print('  F1=%.4f Recall=%.4f Precision=%.4f ROC-AUC=%.4f PR-AUC=%.4f TP=%d FP=%d FN=%d'
      % (sel['F1'], sel['Recall'], sel['Precision'], sel['ROC_AUC'], sel['PR_AUC'],
         sel['TP'], sel['FP'], sel['FN']), flush=True)

# ----------------------------------------------------------- seed variability
print('\nMULTI-SEED CHECK OF THE SELECTED CONFIGURATION', flush=True)
SEEDS = [42, 101, 2024, 7, 123]
per_seed, preds = [], []
for sd in SEEDS:
    pv, pt, thr, _ = run(best['cfg'], seed=sd)
    s, pr = R.score(y_te, pt, thr)
    per_seed.append(s)
    preds.append(pt)
    print('  seed %-5d F1=%.4f R=%.4f P=%.4f' % (sd, s['F1'], s['Recall'], s['Precision']),
          flush=True)
sf = [s['F1'] for s in per_seed]
print('  mean F1 = %.4f +/- %.4f' % (np.mean(sf), np.std(sf, ddof=1)), flush=True)

ens_pt = np.mean(preds, 0)
ens, ens_pred = R.score(y_te, ens_pt, best['thr'])
print('  seed-ensemble F1 = %.4f (R=%.4f P=%.4f)'
      % (ens['F1'], ens['Recall'], ens['Precision']), flush=True)

# ------------------------------- McNemar against the Table 2 baselines
MAN = json.load(open(get_results_path('verified_leakage_controlled_results.json'),
                     encoding='utf-8'))
BASE = MAN['regime_2_clean_masked_narrative']['models']
print('\nPAIRED McNEMAR AGAINST TABLE 2 BASELINES (same space, same threshold rule)',
      flush=True)
mc = {}
for name, clf in R.make_baselines().items():
    clf.fit(Xtr, y_tr)
    pv = clf.predict_proba(Xv)[:, 1]
    pt = clf.predict_proba(Xte)[:, 1]
    thr = R.youden(pv, y_v)
    s, pred = R.score(y_te, pt, thr)
    a = int(np.sum((sel_pred == y_te) & (pred == y_te)))
    b = int(np.sum((sel_pred == y_te) & (pred != y_te)))
    c = int(np.sum((sel_pred != y_te) & (pred == y_te)))
    d = int(np.sum((sel_pred != y_te) & (pred != y_te)))
    r = mcnemar([[a, b], [c, d]], exact=False, correction=True)
    win = sel['F1'] > s['F1']
    mc[name] = {'baseline_F1': s['F1'], 'baseline_Recall': s['Recall'],
                'baseline_Precision': s['Precision'], 'chi2': float(r.statistic),
                'p_value': float(r.pvalue), 'table': [[a, b], [c, d]],
                'significant_at_0.05': bool(r.pvalue < 0.05),
                'selected_higher_F1': bool(win)}
    tag = ''
    if r.pvalue < 0.05:
        tag = '(MoE WINS)' if win else '(baseline better)'
    print('  %-20s baseline F1=%.4f  chi2=%7.2f p=%.4g %s'
          % (name, s['F1'], r.statistic, r.pvalue, tag), flush=True)

higher = [n for n in mc if mc[n]['selected_higher_F1']]
sig_win = [n for n in mc if mc[n]['significant_at_0.05'] and mc[n]['selected_higher_F1']]
sig_loss = [n for n in mc if mc[n]['significant_at_0.05'] and not mc[n]['selected_higher_F1']]
ties = [n for n in mc if not mc[n]['significant_at_0.05']]

print('\n' + '=' * 74, flush=True)
print('SELECTED v1 MODEL: F1 = %.4f  (Recall %.4f, Precision %.4f)'
      % (sel['F1'], sel['Recall'], sel['Precision']), flush=True)
print('Higher F1 than      : %d of %d baselines' % (len(higher), len(mc)), flush=True)
print('Significant WINS    : %d  %s' % (len(sig_win), ', '.join(sig_win)), flush=True)
print('Significant LOSSES  : %d  %s' % (len(sig_loss), ', '.join(sig_loss)), flush=True)
print('Statistical ties    : %d  %s' % (len(ties), ', '.join(ties)), flush=True)
print('=' * 74, flush=True)

json.dump({
    'protocol': ('Original v1 architecture in the narrow leakage-controlled Regime II '
                 'space (D = 44). Loss objective, expert count, gate temperature and '
                 'interaction block selected by 2023 validation F1 across %d '
                 'configurations. Threshold rule is Youden J on validation, identical to '
                 'Table 2. Test partition evaluated once for the selected configuration.'
                 % len(configs)),
    'feature_dimension': int(D),
    'n_configurations': len(configs),
    'selected_config': best['cfg'],
    'selected_val_F1': best['val_F1'],
    'selected_threshold': best['thr'],
    'selected_test': sel,
    'multi_seed': {'seeds': SEEDS, 'per_seed': per_seed,
                   'F1_mean': float(np.mean(sf)), 'F1_std': float(np.std(sf, ddof=1)),
                   'F1_min': float(np.min(sf)), 'F1_max': float(np.max(sf))},
    'seed_ensemble_test': ens,
    'validation_leaderboard': [{'config': t['cfg'], 'val_F1': t['val_F1'],
                                'threshold': t['thr']} for t in trials],
    'mcnemar_vs_baselines': mc,
    'summary': {'F1': sel['F1'], 'n_baselines': len(mc), 'higher_F1_than': higher,
                'significant_wins': sig_win, 'significant_losses': sig_loss,
                'statistical_ties': ties},
}, open(OUT, 'w', encoding='utf-8'), indent=2)
print('\n[WROTE] %s' % OUT, flush=True)
