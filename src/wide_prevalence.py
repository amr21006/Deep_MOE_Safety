from paths import get_data_path, get_results_path
"""
Prevalence-adjusted operating characteristics for the wide-representation model.

No training is required: the positive predictive value at any assumed prior
follows analytically from the sensitivity and specificity already recorded in
verified_v2_results.json by Bayes inversion. This keeps the deployment analysis
consistent between the narrow and wide representations without re-fitting.

Output: appends 'deployment_prevalence_sensitivity' to
        Codes/verified_v2_results.json and writes tables_representation_prev.md
"""
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
P = get_results_path('verified_v2_results.json')
D = json.load(open(P, encoding='utf-8'))

V2 = D['v2_test']
NARROW = json.load(open(get_results_path('verified_leakage_controlled_results.json'),
                        encoding='utf-8'))
COHORT = NARROW['splits']['test_2024_2025']['prevalence']

se, sp = V2['Recall'], V2['Specificity']
rows = {}
for pi in [0.001, 0.005, 0.01, 0.02, 0.05, COHORT]:
    fpr = 1 - sp
    ppv = se * pi / (se * pi + fpr * (1 - pi))
    alarm = se * pi + fpr * (1 - pi)
    rows['%.4f' % pi] = {
        'prevalence': pi, 'PPV': float(ppv),
        'alerts_per_1000_screened': float(alarm * 1000),
        'true_alerts_per_1000_screened': float(se * pi * 1000),
        'false_alerts_per_1000_screened': float(fpr * (1 - pi) * 1000),
    }

D['deployment_prevalence_sensitivity'] = {
    'basis': ('Bayes inversion of the wide-representation operating point; no refitting '
              'is involved, the classifier is identical across rows and only the assumed '
              'prior prevalence changes.'),
    'sensitivity': se, 'specificity': sp, 'rows': rows,
}
json.dump(D, open(P, 'w', encoding='utf-8'), indent=2)

L = ['## Table 10: Wide-Representation Operating Point Under Deployment Base Rates', '']
L.append('| Assumed prevalence | PPV (precision) | Alerts per 1,000 screened | '
         'True alerts | False alerts | False alerts per true alert |')
L.append('|:---:|:---:|:---:|:---:|:---:|:---:|')
for k in sorted(rows, key=lambda z: float(z)):
    r = rows[k]
    lab = '%.2f%%' % (r['prevalence'] * 100)
    if abs(r['prevalence'] - COHORT) < 1e-9:
        lab = '**%.2f%% (cohort)**' % (r['prevalence'] * 100)
    ratio = r['false_alerts_per_1000_screened'] / max(r['true_alerts_per_1000_screened'],
                                                      1e-9)
    L.append('| %s | %.2f%% | %.1f | %.1f | %.1f | %.1f : 1 |'
             % (lab, r['PPV'] * 100, r['alerts_per_1000_screened'],
                r['true_alerts_per_1000_screened'],
                r['false_alerts_per_1000_screened'], ratio))
L.append('')
r1 = rows['0.0100']
narrow_h = NARROW['regime_2_clean_masked_narrative']['models']['Deep MoE']
n_se, n_sp = narrow_h['Recall'], narrow_h['Specificity']
n_ppv = n_se * 0.01 / (n_se * 0.01 + (1 - n_sp) * 0.99)
L.append('*Notes: Derived by Bayes inversion of the wide-representation operating point '
         '(sensitivity = %.4f, specificity = %.4f); the classifier is unchanged across '
         'rows and only the assumed prior prevalence varies. The cohort row reflects the '
         'OSHA statutory reporting threshold, not the base rate of severe amputation '
         'among planned construction tasks. At a 1%% task-level prevalence the model '
         'yields a positive predictive value of %.2f%%, or about %.0f false alerts per '
         'true alert, against %.2f%% for the narrow representation at the same assumed '
         'prevalence. Widening the representation therefore improves the deployable '
         'operating point by a factor of roughly %.1f in precision at low base rates, '
         'but does not remove the constraint: the screening threshold must still be set '
         'from the site alert budget and the cost asymmetry between a missed amputation '
         'and a redundant verification, not from the threshold that maximises $F_1$ on '
         'this cohort.*'
         % (se, sp, r1['PPV'] * 100,
            r1['false_alerts_per_1000_screened'] / r1['true_alerts_per_1000_screened'],
            n_ppv * 100, (r1['PPV'] / n_ppv)))
L.append('')

out = os.path.join(ROOT, 'tables_representation_prev.md')
open(out, 'w', encoding='utf-8', newline='\n').write('\n'.join(L))
print('[WROTE]', out)
print('  wide sensitivity %.4f specificity %.4f' % (se, sp))
for k in sorted(rows, key=lambda z: float(z)):
    r = rows[k]
    print('   prevalence %6.2f%%  PPV %6.2f%%  alerts/1000 %6.1f'
          % (r['prevalence'] * 100, r['PPV'] * 100, r['alerts_per_1000_screened']))
print('  narrow PPV at 1%%: %.2f%%  ->  wide PPV at 1%%: %.2f%%'
      % (n_ppv * 100, r1['PPV'] * 100))
