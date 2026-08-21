"""
Leakage-controlled re-execution of the Deep MoE OSHA severe-injury benchmark.

Context: the previously reported benchmark placed the OSHA `Nature` field
(injury-nature code; 1311 = "Amputations") and `Part of Body` in the feature
matrix. Those are post-incident diagnostic codes that encode the target, so the
prior headline numbers are leakage artifacts. This script re-runs the whole
evaluation in an explicitly leakage-controlled feature space and records the
size of the leakage gap.

Output: Codes/verified_leakage_controlled_results.json
"""
import json
import os
import re
import warnings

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
from sklearn.metrics import (f1_score, recall_score, precision_score, roc_auc_score,
                             precision_recall_curve, auc, confusion_matrix)
from lightgbm import LGBMClassifier
from xgboost import XGBClassifier
from statsmodels.stats.contingency_tables import mcnemar

warnings.filterwarnings('ignore')

HERE = os.path.dirname(os.path.abspath(__file__))
from paths import get_data_path, get_results_path
CSV = get_data_path('construction_osha_dataset.csv')
OUT = get_results_path('verified_leakage_controlled_results.json')
RS = 42
np.random.seed(RS)
torch.manual_seed(RS)
device = 'cpu'

# --------------------------------------------------------------------- data
df = pd.read_csv(CSV, low_memory=False)
df['EventDate'] = pd.to_datetime(df['EventDate'], errors='coerce')
df = df.dropna(subset=['EventDate']).sort_values('EventDate').reset_index(drop=True)
df['Year'] = df['EventDate'].dt.year
df['Month_sin'] = np.sin(2 * np.pi * df['EventDate'].dt.month / 12)
df['Month_cos'] = np.cos(2 * np.pi * df['EventDate'].dt.month / 12)
df['DayOfWeek_sin'] = np.sin(2 * np.pi * df['EventDate'].dt.dayofweek / 7)
df['DayOfWeek_cos'] = np.cos(2 * np.pi * df['EventDate'].dt.dayofweek / 7)
df['Quarter'] = df['EventDate'].dt.quarter
df['has_inspection'] = df['Inspection'].notna().astype(int)
df['has_secondary_source'] = df['Secondary Source'].notna().astype(int)
df['y'] = (df['Amputation'].astype(float) >= 1).astype(int)

train_df = df[df.Year <= 2022].reset_index(drop=True)
val_df = df[df.Year == 2023].reset_index(drop=True)
test_df = df[df.Year >= 2024].reset_index(drop=True)
y_tr, y_v, y_te = train_df.y.values, val_df.y.values, test_df.y.values

splits = {}
for key, d in [('train_2015_2022', train_df), ('val_2023', val_df),
               ('test_2024_2025', test_df)]:
    splits[key] = {'N': int(len(d)), 'positives': int(d.y.sum()),
                   'negatives': int((1 - d.y).sum()),
                   'prevalence': float(d.y.mean())}

OUTCOME_CODE_COLS = ['Nature', 'Part of Body']
ANTECEDENT_NUM = ['Latitude', 'Longitude', 'Event', 'Source', 'Primary NAICS']
TEMPORAL = ['Month_sin', 'Month_cos', 'DayOfWeek_sin', 'DayOfWeek_cos',
            'Quarter', 'has_inspection', 'has_secondary_source']

for c in OUTCOME_CODE_COLS + ANTECEDENT_NUM:
    med = train_df[c].median()
    for d in (train_df, val_df, test_df):
        d[c] = d[c].fillna(med)

# ---------------------------------------- outcome-token masking (12 root patterns)
OUTCOME_PATTERN = (r'\b(amputat\w*|sever\w*|cut\s*off|loss\s*of|decapitat\w*|fractur\w*'
                   r'|hospitaliz\w*|admit\w*|injur\w*|fatal\w*|died|kill\w*)\b')


def mask_text(s):
    return s.fillna('').astype(str).apply(
        lambda t: re.sub(OUTCOME_PATTERN, '[MASK]', t, flags=re.I))


def build_text(masked):
    tf = TfidfVectorizer(max_features=150, stop_words='english', min_df=3,
                         max_df=0.85, ngram_range=(1, 3), sublinear_tf=True)
    if masked:
        get = lambda d: mask_text(d['Final Narrative'])
    else:
        get = lambda d: d['Final Narrative'].fillna('').astype(str)
    A = tf.fit_transform(get(train_df))
    B = tf.transform(get(val_df))
    C = tf.transform(get(test_df))
    sv = TruncatedSVD(n_components=32, random_state=RS)
    cols = ['narr_%d' % i for i in range(32)]
    return (pd.DataFrame(sv.fit_transform(A), columns=cols),
            pd.DataFrame(sv.transform(B), columns=cols),
            pd.DataFrame(sv.transform(C), columns=cols))


TXT_MASKED = build_text(True)
TXT_RAW = build_text(False)


def make_space(include_outcome_codes, text):
    """text in {'none', 'masked', 'raw'}"""
    base = (OUTCOME_CODE_COLS if include_outcome_codes else []) + ANTECEDENT_NUM + TEMPORAL
    frames = [[train_df[base].reset_index(drop=True)],
              [val_df[base].reset_index(drop=True)],
              [test_df[base].reset_index(drop=True)]]
    if text != 'none':
        T = TXT_MASKED if text == 'masked' else TXT_RAW
        for i in range(3):
            frames[i].append(T[i])
    Xs = [pd.concat(p, axis=1) for p in frames]
    sc = StandardScaler()
    return sc.fit_transform(Xs[0]), sc.transform(Xs[1]), sc.transform(Xs[2]), int(Xs[0].shape[1])


# -------------------------------------------------------------------- model
class DeepMoE(nn.Module):
    """Dense soft-gated Mixture of Experts.

    Experts are SiLU-activated MLPs. The pre-gate interaction block is a learned
    linear residual map: with one feature token the softmax spans a single key and
    is identically 1, so the block reduces to x + W_v x. Reported as such.
    """

    def __init__(self, input_dim, num_experts=8, hidden_dim=64, temperature=0.7,
                 use_attention=True, topk=None):
        super().__init__()
        self.use_attention = use_attention
        self.tau = temperature
        self.topk = topk
        if use_attention:
            self.q = nn.Linear(input_dim, input_dim)
            self.k = nn.Linear(input_dim, input_dim)
            self.v = nn.Linear(input_dim, input_dim)
            self.scale = np.sqrt(input_dim)
        self.gating = nn.Sequential(nn.Linear(input_dim, 64), nn.SiLU(),
                                    nn.Dropout(0.2), nn.Linear(64, num_experts))
        self.experts = nn.ModuleList([nn.Sequential(
            nn.Linear(input_dim, hidden_dim), nn.LayerNorm(hidden_dim), nn.SiLU(),
            nn.BatchNorm1d(hidden_dim), nn.Dropout(0.2),
            nn.Linear(hidden_dim, hidden_dim // 2), nn.SiLU(),
            nn.Linear(hidden_dim // 2, 1), nn.Sigmoid()) for _ in range(num_experts)])

    def forward(self, x):
        if self.use_attention:
            q = self.q(x).unsqueeze(1)
            k = self.k(x).unsqueeze(1)
            v = self.v(x).unsqueeze(1)
            attn = F.softmax(torch.bmm(q, k.transpose(1, 2)) / self.scale, dim=-1)
            xf = x + torch.bmm(attn, v).squeeze(1)
        else:
            xf = x
        logits = self.gating(xf) / self.tau
        if self.topk:
            thr = logits.topk(self.topk, dim=-1).values[:, -1:]
            logits = logits.masked_fill(logits < thr, float('-inf'))
        w = F.softmax(logits, dim=-1)
        eo = torch.stack([e(x) for e in self.experts], dim=1)
        return torch.sum(w.unsqueeze(-1) * eo, dim=1).squeeze(-1)


class FocalLoss(nn.Module):
    def __init__(self, alpha=0.85, gamma=3.0):
        super().__init__()
        self.a = alpha
        self.g = gamma

    def forward(self, p, y):
        p = torch.clamp(p, 1e-6, 1 - 1e-6)
        bce = F.binary_cross_entropy(p, y, reduction='none')
        pt = torch.exp(-bce)
        at = self.a * y + (1 - self.a) * (1 - y)
        return (at * (1 - pt) ** self.g * bce).mean()


def youden(p_val, yv):
    best, thr = -1.0, 0.5
    for t in np.linspace(0.01, 0.99, 100):
        cm = confusion_matrix(yv, (p_val >= t).astype(int))
        if cm.shape == (2, 2):
            sens = cm[1, 1] / max(cm[1, 1] + cm[1, 0], 1)
            spec = cm[0, 0] / max(cm[0, 0] + cm[0, 1], 1)
            if sens + spec - 1 > best:
                best, thr = sens + spec - 1, t
    return float(thr)


def score(y_true, p, thr):
    pred = (p >= thr).astype(int)
    cm = confusion_matrix(y_true, pred)
    tp, fp, fn, tn = int(cm[1, 1]), int(cm[0, 1]), int(cm[1, 0]), int(cm[0, 0])
    pr, rc, _ = precision_recall_curve(y_true, p)
    out = {'F1': float(f1_score(y_true, pred)),
           'Recall': float(recall_score(y_true, pred)),
           'Precision': float(precision_score(y_true, pred, zero_division=0)),
           'ROC_AUC': float(roc_auc_score(y_true, p)),
           'PR_AUC': float(auc(rc, pr)),
           'TP': tp, 'FP': fp, 'FN': fn, 'TN': tn,
           'Threshold': thr,
           'Specificity': float(tn / max(tn + fp, 1))}
    return out, pred


def run_moe(Xtr, Xv, Xte, seed=42, num_experts=8, temperature=0.7,
            use_attention=True, topk=None, gamma=3.0, alpha=0.85, focal=True):
    torch.manual_seed(seed)
    np.random.seed(seed)
    m = DeepMoE(Xtr.shape[1], num_experts=num_experts, temperature=temperature,
                use_attention=use_attention, topk=topk).to(device)
    opt = torch.optim.AdamW(m.parameters(), lr=1e-3, weight_decay=1e-4)
    lf = FocalLoss(alpha, gamma) if focal else nn.BCELoss()
    dl = DataLoader(TensorDataset(torch.tensor(Xtr, dtype=torch.float32),
                                  torch.tensor(y_tr, dtype=torch.float32)),
                    batch_size=256, shuffle=True)
    for _ in range(30):
        m.train()
        for bx, by in dl:
            opt.zero_grad()
            loss = lf(m(bx), by)
            loss.backward()
            opt.step()
    m.eval()
    with torch.no_grad():
        pv = m(torch.tensor(Xv, dtype=torch.float32)).numpy()
        pt = m(torch.tensor(Xte, dtype=torch.float32)).numpy()
    thr = youden(pv, y_v)
    s, pred = score(y_te, pt, thr)
    return s, pt, pred


def make_baselines():
    return {
        'Extra Trees': ExtraTreesClassifier(n_estimators=200, random_state=42),
        'Random Forest': RandomForestClassifier(n_estimators=200, random_state=42),
        'LightGBM': LGBMClassifier(n_estimators=200, learning_rate=0.05,
                                   random_state=42, verbose=-1),
        'XGBoost': XGBClassifier(n_estimators=200, learning_rate=0.05,
                                 eval_metric='logloss', random_state=42),
        'Gradient Boosting': GradientBoostingClassifier(n_estimators=200, random_state=42),
        'AdaBoost': AdaBoostClassifier(n_estimators=200, random_state=42),
        'SVM (RBF)': SVC(kernel='rbf', probability=True, random_state=42),
        'Logistic Regression': LogisticRegression(max_iter=1000, random_state=42),
        'K-Nearest Neighbors': KNeighborsClassifier(n_neighbors=7),
        'Naive Bayes': GaussianNB(),
        'Decision Tree': DecisionTreeClassifier(random_state=42),
    }


def benchmark(tag, include_codes, text):
    Xtr, Xv, Xte, D = make_space(include_codes, text)
    print('\n=== %s  (D=%d) ===' % (tag, D), flush=True)
    res, mc = {}, {}
    s, p_moe, moe_pred = run_moe(Xtr, Xv, Xte)
    res['Deep MoE'] = s
    print('  %-20s F1=%.4f R=%.4f P=%.4f ROC=%.4f TP=%d FP=%d'
          % ('Deep MoE', s['F1'], s['Recall'], s['Precision'], s['ROC_AUC'],
             s['TP'], s['FP']), flush=True)
    for name, clf in make_baselines().items():
        clf.fit(Xtr, y_tr)
        pv = clf.predict_proba(Xv)[:, 1]
        pt = clf.predict_proba(Xte)[:, 1]
        thr = youden(pv, y_v)
        sb, pred = score(y_te, pt, thr)
        res[name] = sb
        a = int(np.sum((moe_pred == y_te) & (pred == y_te)))
        b = int(np.sum((moe_pred == y_te) & (pred != y_te)))
        c = int(np.sum((moe_pred != y_te) & (pred == y_te)))
        dd = int(np.sum((moe_pred != y_te) & (pred != y_te)))
        r = mcnemar([[a, b], [c, dd]], exact=False, correction=True)
        mc[name] = {'chi2': float(r.statistic), 'p_value': float(r.pvalue),
                    'table': [[a, b], [c, dd]],
                    'significant_at_0.05': bool(r.pvalue < 0.05)}
        print('  %-20s F1=%.4f R=%.4f P=%.4f ROC=%.4f TP=%3d FP=%3d chi2=%7.2f p=%.4g'
              % (name, sb['F1'], sb['Recall'], sb['Precision'], sb['ROC_AUC'],
                 sb['TP'], sb['FP'], r.statistic, r.pvalue), flush=True)
    return {'feature_dimension': D, 'models': res, 'mcnemar_vs_DeepMoE': mc}, (Xtr, Xv, Xte), p_moe



if __name__ == "__main__":
    report = {
        'splits': splits,
        'notes': ('Leakage-controlled re-execution. The OUTCOME-CODE space retains the OSHA '
                  'post-incident diagnostic fields Nature and Part of Body; the CLEAN space '
                  'excludes them. Decision thresholds are calibrated by Youden J on the 2023 '
                  'validation partition for every model, then applied unchanged to the '
                  '2024-2025 prospective test partition.'),
    }

    # --------------- leakage diagnostic: trivial lookup on the Nature code
    NAT = [1311, 1220, 1221]
    pred_nat = test_df['Nature'].isin(NAT).astype(int).values
    cm = confusion_matrix(y_te, pred_nat)
    report['leakage_diagnostic_nature_lookup'] = {
        'rule': ('Nature code in {1311 Amputations, 1220 Amputations/avulsions/enucleations '
                 'unspecified, 1221 Amputations involving bone loss} -> predict amputation'),
        'F1': float(f1_score(y_te, pred_nat)),
        'Recall': float(recall_score(y_te, pred_nat)),
        'Precision': float(precision_score(y_te, pred_nat)),
        'TP': int(cm[1, 1]), 'FP': int(cm[0, 1]), 'FN': int(cm[1, 0]), 'TN': int(cm[0, 0]),
        'nature_code_purity_full_dataset': {str(c): float(df.loc[df.Nature == c, 'y'].mean())
                                            for c in NAT},
        'share_of_all_positives_covered': float(df.Nature.isin(NAT)[df.y == 1].mean()),
    }
    print('\nLEAKAGE DIAGNOSTIC (Nature code lookup): F1=%.4f R=%.4f P=%.4f'
          % (report['leakage_diagnostic_nature_lookup']['F1'],
             report['leakage_diagnostic_nature_lookup']['Recall'],
             report['leakage_diagnostic_nature_lookup']['Precision']), flush=True)

    # --------------- four evaluation regimes
    r0, _, _ = benchmark('REGIME 0 (diagnostic only: Nature + Part of Body retained, masked narrative)',
                         True, 'masked')
    report['regime_0_outcome_codes_masked_text'] = r0

    r1, _, _ = benchmark('REGIME 1 (clean antecedent structured only, no narrative)', False, 'none')
    report['regime_1_clean_structured_only'] = r1

    r2, SP2, p_moe2 = benchmark('REGIME 2 HEADLINE (clean antecedent + outcome-masked narrative)',
                                False, 'masked')
    report['regime_2_clean_masked_narrative'] = r2

    r3, _, _ = benchmark('REGIME 3 (clean antecedent + unmasked narrative, retrospective triage)',
                         False, 'raw')
    report['regime_3_clean_raw_narrative'] = r3

    # --------------- component ablation in the CLEAN headline space
    print('\n=== COMPONENT ABLATION (clean Regime 2 space) ===', flush=True)
    Xtr2, Xv2, Xte2 = SP2
    ABL = [
        ('A1_monolithic_MLP_BCE', dict(num_experts=1, use_attention=False, focal=True,
                                       alpha=0.5, gamma=0.0)),
        ('A2_monolithic_MLP_focal', dict(num_experts=1, use_attention=False, focal=True)),
        ('A3_MoE8_softgate_BCE', dict(num_experts=8, use_attention=False, focal=True,
                                      alpha=0.5, gamma=0.0)),
        ('A4_MoE8_softgate_focal', dict(num_experts=8, use_attention=False, focal=True)),
        ('A5_MoE8_softgate_focal_interaction', dict(num_experts=8, use_attention=True, focal=True)),
        ('A6_MoE8_top1_focal_interaction', dict(num_experts=8, use_attention=True, focal=True, topk=1)),
        ('A7_MoE8_top2_focal_interaction', dict(num_experts=8, use_attention=True, focal=True, topk=2)),
    ]
    abl = {}
    for name, kw in ABL:
        s, _, _ = run_moe(Xtr2, Xv2, Xte2, seed=42, **kw)
        abl[name] = s
        print('  %-38s F1=%.4f R=%.4f P=%.4f ROC=%.4f PR=%.4f TP=%3d FP=%3d thr=%.4f'
              % (name, s['F1'], s['Recall'], s['Precision'], s['ROC_AUC'], s['PR_AUC'],
                 s['TP'], s['FP'], s['Threshold']), flush=True)
    report['component_ablation_clean'] = abl

    # --------------- expert-count sensitivity (clean space)
    print('\n=== EXPERT COUNT SENSITIVITY (clean space) ===', flush=True)
    ks = {}
    for K in [2, 4, 6, 8, 10, 12]:
        s, _, _ = run_moe(Xtr2, Xv2, Xte2, seed=42, num_experts=K)
        ks['K_%d' % K] = s
        print('  K=%-3d F1=%.4f R=%.4f P=%.4f ROC=%.4f' % (K, s['F1'], s['Recall'],
                                                           s['Precision'], s['ROC_AUC']), flush=True)
    report['expert_count_sensitivity_clean'] = ks

    # --------------- multi-seed variance (clean space)
    print('\n=== MULTI-SEED VARIANCE (clean space) ===', flush=True)
    seeds = [42, 101, 2024, 7, 123]
    per_seed = []
    for sd in seeds:
        s, _, _ = run_moe(Xtr2, Xv2, Xte2, seed=sd)
        per_seed.append(s)
        print('  seed %-5d F1=%.4f R=%.4f P=%.4f' % (sd, s['F1'], s['Recall'], s['Precision']),
              flush=True)
    f1s = [s['F1'] for s in per_seed]
    rcs = [s['Recall'] for s in per_seed]
    report['multi_seed_clean'] = {
        'seeds': seeds, 'per_seed': per_seed,
        'F1_mean': float(np.mean(f1s)), 'F1_std': float(np.std(f1s, ddof=1)),
        'F1_min': float(np.min(f1s)), 'F1_max': float(np.max(f1s)),
        'Recall_mean': float(np.mean(rcs)), 'Recall_std': float(np.std(rcs, ddof=1)),
    }
    print('  Mean F1 = %.4f +/- %.4f (sd, n=5)' % (report['multi_seed_clean']['F1_mean'],
                                                   report['multi_seed_clean']['F1_std']), flush=True)

    # --------------- bootstrap CI on the clean headline operating point
    print('\n=== BOOTSTRAP CI (clean headline, 1000 resamples) ===', flush=True)
    thr2 = report['regime_2_clean_masked_narrative']['models']['Deep MoE']['Threshold']
    pred2 = (p_moe2 >= thr2).astype(int)
    rng = np.random.default_rng(42)
    n = len(y_te)
    bf1, bre, bpr = [], [], []
    for _ in range(1000):
        idx = rng.integers(0, n, n)
        yt, yp = y_te[idx], pred2[idx]
        if yt.sum() == 0:
            continue
        bf1.append(f1_score(yt, yp, zero_division=0))
        bre.append(recall_score(yt, yp, zero_division=0))
        bpr.append(precision_score(yt, yp, zero_division=0))


    def ci(v):
        v = np.asarray(v)
        return {'mean': float(v.mean()), 'sd': float(v.std(ddof=1)),
                'ci95_low': float(np.percentile(v, 2.5)),
                'ci95_high': float(np.percentile(v, 97.5))}


    report['bootstrap_clean_headline'] = {'n_resamples': len(bf1), 'threshold': thr2,
                                          'F1': ci(bf1), 'Recall': ci(bre), 'Precision': ci(bpr)}
    print('  F1  mean=%.4f  95%% CI [%.4f, %.4f]' % (report['bootstrap_clean_headline']['F1']['mean'],
                                                     report['bootstrap_clean_headline']['F1']['ci95_low'],
                                                     report['bootstrap_clean_headline']['F1']['ci95_high']),
          flush=True)

    # --------------- deployment prevalence sensitivity (Bayes-adjusted PPV)
    mh = report['regime_2_clean_masked_narrative']['models']['Deep MoE']
    se, sp = mh['Recall'], mh['Specificity']
    prev_rows = {}
    for pi in [0.001, 0.005, 0.01, 0.02, 0.05, 0.1406]:
        fpr = 1 - sp
        ppv = se * pi / (se * pi + fpr * (1 - pi))
        alarm = se * pi + fpr * (1 - pi)
        prev_rows['%.4f' % pi] = {
            'prevalence': pi, 'PPV': float(ppv), 'alarm_rate': float(alarm),
            'alerts_per_1000_screened': float(alarm * 1000),
            'true_alerts_per_1000_screened': float(se * pi * 1000),
            'false_alerts_per_1000_screened': float(fpr * (1 - pi) * 1000),
        }
    report['deployment_prevalence_sensitivity'] = {
        'basis': 'Bayes inversion of the clean Regime 2 Deep MoE operating point',
        'sensitivity': se, 'specificity': sp, 'rows': prev_rows}
    print('\n=== DEPLOYMENT PREVALENCE SENSITIVITY (clean headline) ===', flush=True)
    for k, v in prev_rows.items():
        print('  prevalence=%6.2f%%  PPV=%6.2f%%  alerts/1000=%6.1f (true %.1f, false %.1f)'
              % (v['prevalence'] * 100, v['PPV'] * 100, v['alerts_per_1000_screened'],
                 v['true_alerts_per_1000_screened'], v['false_alerts_per_1000_screened']), flush=True)

    with open(OUT, 'w', encoding='utf-8') as f:
        json.dump(report, f, indent=2)
    print('\n[WROTE] %s' % OUT, flush=True)
