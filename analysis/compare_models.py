"""
Test comparison of all models. Reads the stored scores (scores/*/) and writes outputs/comparison.json; every statistic is
computed from frozen scores and no setting is chosen here. Deep MoE is the reference of every paired comparison.

Per model: calibration average precision; test precision-recall and ROC areas and Brier score; F1, precision, recall and
counts at the threshold that maximizes F1 on the calibration partition; McNemar test (continuity-corrected) with
Benjamini-Hochberg adjustment; false positives at matched test recall (90%, 95% and 98%) with paired bootstrap intervals;
operating points set on the calibration partition for the same recall levels; paired bootstrap intervals of the area
differences; seeds, training time and size.
Usage: python analysis/compare_models.py
"""
import glob
import json
import math
import os
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import (average_precision_score, brier_score_loss, confusion_matrix, f1_score,
                             precision_recall_curve, roc_auc_score)
from statsmodels.stats.contingency_tables import mcnemar
from statsmodels.stats.multitest import multipletests

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
RES = os.path.join(ROOT, 'scores')
OUT = os.path.join(ROOT, 'outputs')
REF = 'Deep MoE'
FRESH = os.path.join(ROOT, 'data', 'test_mar_dec2025.csv')
N_BOOT = 2000
sys.path.insert(0, os.path.join(ROOT, 'models'))
import cohort as L  # noqa: E402


FAILED_RUN_GAP = 0.10   # a seed whose calibration AP falls more than this below the best seed of its learner


def drop_failed_runs(z, gap=FAILED_RUN_GAP):
    """Convergence rule for every learner with several seeds: a seed whose average precision on the calibration
    partition falls more than `gap` below the best seed of the same learner is a failed run and leaves the seed
    average. Only calibration data decide. The rule was set after the first scoring of the test partition."""
    if 'PT' not in z or 'PV' not in z or len(z['PT']) < 2:
        return z, []
    cal = np.array([average_precision_score(z['yv'], p) for p in z['PV']])
    keep = cal >= cal.max() - gap
    dropped = [int(i) for i in np.where(~keep)[0]]
    z = dict(z)
    z['PT_all'], z['cal_AP_all'] = z['PT'], cal
    if dropped:
        z['PT'], z['PV'] = z['PT'][keep], z['PV'][keep]
        z['pt'], z['pv'] = z['PT'].mean(0), z['PV'].mean(0)
    return z, dropped


# further forms of a benchmark learner scored on the same fold under another task name: task -> [(task, suffix)]
# confirm2lr: the fine-tuned transformer with the two learning-rate groups of Deep MoE (encoder 5e-5, head 1e-3)
EXTRA_FORMS = {'confirm': [('confirm2lr', ', two learning rates')]}


def load_task(task, runs=None):
    """runs: {model name: run name}, read from run__<name>__<task>.npz."""
    fams = {}
    for t, suffix in [(task, '')] + EXTRA_FORMS.get(task, []):
        for f in glob.glob(os.path.join(RES, '*', t + '__*.npz')):
            js = f[:-4] + '.json'
            rec = json.load(open(js))
            z = np.load(f)
            zz, dropped = drop_failed_runs({k: z[k] for k in z.files})
            rec['failed_runs_dropped'] = dropped
            rec['family'] = rec['family'] + suffix
            fams[rec['family']] = {'z': zz, 'rec': rec}
    for disp, name in (runs or {}).items():
        hits = glob.glob(os.path.join(RES, '*', 'run__%s__%s.npz' % (name, task)))
        if len(hits) != 1:
            raise SystemExit('expected one result for %s on %s, found %d' % (name, task, len(hits)))
        z = np.load(hits[0])
        rec = json.load(open(hits[0][:-4] + '.json'))
        rec['family'] = disp
        rec['selected'] = rec.get('cfg')
        zz, dropped = drop_failed_runs({k: z[k] for k in z.files})
        rec['failed_runs_dropped'] = dropped
        fams[disp] = {'z': zz, 'rec': rec}
    return fams


def fp_at_tp(s, y, k):
    pos = np.sort(s[y == 1])[::-1]
    k = min(max(k, 1), len(pos))
    t = pos[k - 1]
    return int(np.sum((s >= t) & (y == 0)))


def mean_prec_high_recall(y, s, lo=0.90, hi=0.99):
    p, r, _ = precision_recall_curve(y, s)
    return float(np.mean([np.max(p[r >= g]) for g in np.round(np.arange(lo, hi + 1e-9, 0.01), 2)]))


def thr_for_recall(scores, y, r):
    pos = np.sort(scores[y == 1])[::-1]
    return float(pos[int(np.ceil(r * len(pos))) - 1])


def counts(y, pred):
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return int(tp), int(fp), int(fn), int(tn)


def pct(a, q):
    return float(np.percentile(a, q))


def analyze(task, ref_name=REF, runs=None):
    F = load_task(task, runs)
    if not F:
        raise SystemExit('no results for ' + task)
    names = sorted(F, key=lambda f: (f != ref_name, f))
    y = F[names[0]]['z']['yte']
    P = int(y.sum())
    for f in names:   # every learner must have scored the same records in the same order
        assert len(F[f]['z']['yte']) == len(y) and (F[f]['z']['yte'] == y).all(), f
        assert (F[f]['z']['yv'] == F[names[0]]['z']['yv']).all(), f
    yv = F[names[0]]['z']['yv']
    split = 'yv2' in F[names[0]]['z']
    out = {'task': task, 'n_test': int(len(y)), 'test_positives': P, 'models': {},
           'bootstrap': {'resamples': N_BOOT, 'seed': 0, 'unit': 'test report'}}
    S, PRED = {}, {}
    for f in names:
        z, rec = F[f]['z'], F[f]['rec']
        pv, pt = z['pv'], z['pt']
        if split:   # thresholds from the second half of 2023, selection from the first half
            thr_y, thr_s = z['yv2'], z['pv2']
        else:
            thr_y, thr_s = yv, pv
        thr, _ = L.best_f1_thr(thr_s, thr_y)
        pred = (pt >= thr).astype(int)
        tp, fp, fn, tn = counts(y, pred)
        m = {'calibration_AP': float(average_precision_score(yv, pv)),
             'PR_AUC': float(average_precision_score(y, pt)), 'ROC_AUC': float(roc_auc_score(y, pt)),
             'F1': float(f1_score(y, pred)), 'precision': tp / max(tp + fp, 1), 'recall': tp / P,
             'TP': tp, 'FP': fp, 'FN': fn, 'threshold_rule': 'calibration F1',
             'mean_precision_recall_0.90_0.99': mean_prec_high_recall(y, pt),
             'selected_config': rec.get('selected'), 'n_seeds': int(len(z['PT'])),
             'failed_runs_dropped': rec.get('failed_runs_dropped', []),
             'search': [{'params': r['params'], 'val_AP': r['val_AP']} for r in rec.get('search', [])]}
        if f != 'Support vector machine (RBF)':
            m['brier_test'] = float(brier_score_loss(y, pt))
            m['brier_calibration'] = float(brier_score_loss(yv, pv))
        if len(z['PT']) > 1:
            per = []
            for a, b in zip(z['PV'] if not split else z['PV2'], z['PT']):
                t_, _ = L.best_f1_thr(a, thr_y)
                per.append(float(f1_score(y, (b >= t_).astype(int))))
            m['single_seed_F1'] = {'mean': float(np.mean(per)), 'sd': float(np.std(per, ddof=1))}
            m['single_seed_PR_AUC'] = {'mean': float(np.mean([average_precision_score(y, b) for b in z['PT']])),
                                       'sd': float(np.std([average_precision_score(y, b) for b in z['PT']], ddof=1))}
            if 'PT_all' in z:   # every seed, before the convergence rule
                allp = [average_precision_score(y, b) for b in z['PT_all']]
                m['single_seed_PR_AUC_all_seeds'] = {'values': [float(v) for v in allp], 'mean': float(np.mean(allp)),
                                                     'sd': float(np.std(allp, ddof=1))}
                m['calibration_AP_by_seed'] = [float(v) for v in z['cal_AP_all']]
        ops = {}
        for r in (0.90, 0.95, 0.98):
            t = thr_for_recall(thr_s, thr_y, r)
            fl = pt >= t
            ops[str(r)] = {'test_recall': float(np.sum(fl & (y == 1)) / P), 'FP': int(np.sum(fl & (y == 0))),
                           'TP': int(np.sum(fl & (y == 1))),
                           'precision': float(np.sum(fl & (y == 1)) / max(fl.sum(), 1)),
                           'flagged_per_amputation': float(fl.sum() / max(np.sum(fl & (y == 1)), 1))}
        m['operating_points_set_on_calibration'] = ops
        m['operating_points'] = ops
        info = rec.get('seed_info', [])
        if info:
            m['train_seconds_per_seed'] = float(np.mean([i.get('train_seconds') or 0 for i in info]))
            ti = [i.get('test_inference_seconds') for i in info if i.get('test_inference_seconds') is not None]
            if ti:
                m['test_inference_seconds_per_seed'] = float(np.mean(ti))
            if info[0].get('parameters'):
                m['parameters'] = int(info[0]['parameters'])
            if info[0].get('peak_gpu_mb'):
                m['peak_gpu_mb'] = float(info[0]['peak_gpu_mb'])
            if 'top_positive' in info[0]:
                m['top_positive'] = info[0]['top_positive']
                m['top_negative'] = info[0]['top_negative']
        out['models'][f] = m
        S[f], PRED[f] = pt, pred
    # calibration-selected learner (no test information)
    best = max(names, key=lambda f: out['models'][f]['calibration_AP'])
    out['calibration_selected_learner'] = best
    # matched recall
    levels = {'recall_0.90': int(math.ceil(0.90 * P)), 'recall_0.95': int(math.ceil(0.95 * P)),
              'recall_0.98': int(math.ceil(0.98 * P))}
    out['matched_levels'] = levels
    for f in names:
        out['models'][f]['FP_at_matched_recall'] = {lv: fp_at_tp(S[f], y, k) for lv, k in levels.items()}
    rng = np.random.default_rng(0)
    boots = [rng.integers(0, len(y), len(y)) for _ in range(N_BOOT)]
    ref = ref_name if ref_name in S else best
    out['reference'] = ref
    others = [f for f in names if f != ref]
    D = {f: {k: [] for k in ['PR_AUC', 'ROC_AUC', 'mean_precision_recall_0.90_0.99'] + list(levels)} for f in others}
    for i in boots:
        yb = y[i]
        Pb = int(yb.sum())
        r_pr, r_roc, r_hr = (average_precision_score(yb, S[ref][i]), roc_auc_score(yb, S[ref][i]),
                             mean_prec_high_recall(yb, S[ref][i]))
        r_fp = {lv: fp_at_tp(S[ref][i], yb, int(math.ceil(k / P * Pb))) for lv, k in levels.items()}
        for f in others:
            s = S[f][i]
            D[f]['PR_AUC'].append(r_pr - average_precision_score(yb, s))
            D[f]['ROC_AUC'].append(r_roc - roc_auc_score(yb, s))
            D[f]['mean_precision_recall_0.90_0.99'].append(r_hr - mean_prec_high_recall(yb, s))
            for lv, k in levels.items():
                D[f][lv].append(fp_at_tp(s, yb, int(math.ceil(k / P * Pb))) - r_fp[lv])
    pvals = []
    for f in others:
        a_ok, b_ok = PRED[ref] == y, PRED[f] == y
        tab = [[int(np.sum(a_ok & b_ok)), int(np.sum(a_ok & ~b_ok))], [int(np.sum(~a_ok & b_ok)), int(np.sum(~a_ok & ~b_ok))]]
        p = float(mcnemar(tab, exact=False, correction=True).pvalue)
        pvals.append(p)
        mr, mf = out['models'][ref], out['models'][f]
        cmp_ = {'mcnemar_p': p, 'mcnemar_table': tab}
        for k in ('PR_AUC', 'ROC_AUC', 'mean_precision_recall_0.90_0.99'):
            cmp_[k + '_ref_minus_model'] = {'diff': mr[k] - mf[k], 'CI95': [pct(D[f][k], 2.5), pct(D[f][k], 97.5)]}
        for lv in levels:
            cmp_['extra_FP_vs_ref_' + lv] = {'diff': mf['FP_at_matched_recall'][lv] - mr['FP_at_matched_recall'][lv],
                                             'CI95': [pct(D[f][lv], 2.5), pct(D[f][lv], 97.5)]}
        out['models'][f]['vs_reference'] = cmp_
    if pvals:
        adj = multipletests(pvals, method='fdr_bh')[1]
        for f, a in zip(others, adj):
            out['models'][f]['vs_reference']['mcnemar_p_BH'] = float(a)
        out['comparisons'] = len(others)
    # gate of Deep MoE
    gkey = 'gate' if task != 'confirm' else 'gate_test'
    if ref in F and gkey in F[ref]['z']:
        G = F[ref]['z'][gkey]
        lead = G.argmax(1) + 1
        if task == 'confirm':
            df = L.load_cohort(os.path.join(ROOT, 'data', 'cohort_2015_feb2025.csv.gz'), fresh=FRESH)
            tr, va, te = L.split_index(df, 'confirm')
            assert len(te) == len(y)
        else:
            df = L.load_cohort(os.path.join(ROOT, 'data', 'cohort_2015_feb2025.csv.gz'))
            tr, va, te = L.split_index(df)
        sub = df.iloc[te].reset_index(drop=True)
        ev = L.division(sub['Event']).to_numpy()
        so = L.division(sub['Source']).to_numpy()
        from scipy.stats import chi2_contingency
        from sklearn.metrics import normalized_mutual_info_score as nmi
        g = {'mean_gate_weight': [float(x) for x in G.mean(0)],
             'lead_amputation': [int(np.sum((lead == k) & (y == 1))) for k in range(1, G.shape[1] + 1)],
             'lead_other': [int(np.sum((lead == k) & (y == 0))) for k in range(1, G.shape[1] + 1)]}
        top = int(np.argmax(g['lead_amputation'])) + 1
        g['amputation_expert'] = top
        g['amputation_expert_weight_ROC_AUC'] = float(roc_auc_score(y, G[:, top - 1]))
        g['agreement_amputation_expert_lead_vs_prediction'] = float(np.mean((lead == top) == (PRED[ref] == 1)))
        for nm, code in (('event_division', ev), ('source_division', so)):
            for lab, msk in (('all', np.ones(len(y), bool)), ('other', y == 0), ('amputation', y == 1)):
                t = pd.crosstab(lead[msk], code[msk])
                t = t.loc[t.sum(1) > 0, t.sum(0) > 0]
                if min(t.shape) > 1:
                    chi2 = chi2_contingency(t, correction=False)[0]
                    g['%s_cramers_v_%s' % (nm, lab)] = float(math.sqrt(chi2 / (t.to_numpy().sum() * (min(t.shape) - 1))))
                g['%s_nmi_%s' % (nm, lab)] = float(nmi(code[msk], lead[msk]))
            t = pd.crosstab(lead, code)
            g[nm + '_crosstab'] = {str(i): {str(c): int(t.loc[i, c]) for c in t.columns} for i in t.index}
        g['nmi_label_vs_lead'] = float(nmi(y, lead))
        out['gate'] = g
    path = os.path.join(OUT, 'comparison.json')
    json.dump(out, open(path, 'w'), indent=1, default=str)
    return out


def show(out):
    print('\n== %s (n=%d, positives=%d), reference %s, calibration-selected %s'
          % (out['task'], out['n_test'], out['test_positives'], out['reference'], out['calibration_selected_learner']))
    print('%-28s %6s %6s %6s %6s %5s %4s %4s | FP@90/95/98 | ops95 rec FP | adjp' % ('model', 'calAP', 'PRAUC', 'ROC', 'F1', 'TP', 'FP', 'FN'))
    for f, m in sorted(out['models'].items(), key=lambda kv: -kv[1]['calibration_AP']):
        fpm = m['FP_at_matched_recall']
        o = m['operating_points']['0.95']
        v = m.get('vs_reference', {})
        print('%-28s %.3f  %.3f  %.3f  %.3f  %4d %4d %4d | %3d %3d %3d | %.3f %3d | %s' % (
            f, m['calibration_AP'], m['PR_AUC'], m['ROC_AUC'], m['F1'], m['TP'], m['FP'], m['FN'],
            fpm['recall_0.90'], fpm['recall_0.95'], fpm['recall_0.98'], o['test_recall'], o['FP'],
            '%.3f' % v['mcnemar_p_BH'] if 'mcnemar_p_BH' in v else 'ref'))


RUNS = {'Deep MoE': 'deep_moe', 'Single-expert control': 'single_expert_control',
        'Mixture of experts, pooled head': 'pooled_head', 'Single expert, pooled head': 'pooled_head_single'}

if __name__ == '__main__':
    show(analyze('confirm', REF, RUNS))
