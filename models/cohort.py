"""
Shared library: cohort loading, calendar partitions, narrative masks, attributes and the classical learners.

Everything that is fitted (imputation, scaling, one-hot levels, TF-IDF vocabulary, hyperparameters, epochs, thresholds)
uses the training and calibration partitions only. split_index defines the partitions: 'confirm' trains on 2015-2023,
calibrates on January 2024 to February 2025 and tests on March to December 2025; 'val2022' and 'val2023' are the
validation years. Nominal codes enter as one-hot groups. text_variant holds the outcome mask, the strict mask (outcome
words plus the vocabulary of injured body parts, injuries and treatment) and the ablation regimes.
"""
import itertools
import json
import os
import random
import re
import time

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
SMOKE = os.environ.get('SMOKE') == '1'
SEEDS = [42] if SMOKE else [42, 101, 2024, 7, 123]
BUDGET = 1 if SMOKE else 8

# ---------------------------------------------------------------- cohort
OUTCOME_PATTERN = (r'\b(amputat\w*|sever\w*|cut\s*off|loss\s*of|decapitat\w*|fractur\w*'
                   r'|hospitaliz\w*|admit\w*|injur\w*|fatal\w*|died|kill\w*)\b')
# Strict regime: the narrative loses the same information as the two excluded
# coded fields. Words come from the OIICS Part of Body and Nature titles of the training years,
# with digit names, finger landmarks and treatment terms. Words with a common construction sense
# (leg of a ladder, back of a truck, boom arm, saw teeth, pipe joint, lost balance, broken ladder)
# are masked only in anatomy context: after a possessive or side word ("his left hand"), before
# "of his/her/their" ("tip of his"), after an already masked body word ("finger tip"), or, for
# broken, lost and removed, before a masked body word ("lost the tip of his finger").
_DIGIT = r'(?:index|middle|ring|little|pinky|pinkie|big|great|small)'
DIGIT_NAME_PATTERN = (r'\b' + _DIGIT + r'(?:\s*(?:,|and|or|&)\s*(?:the\s+|his\s+|her\s+)?' + _DIGIT + r')*'
                      r'(?=\s+(?:finger|fingers|fingertip|fingertips|toe|toes)\b)')
ORDINAL_PATTERN = r'\b(?:first|second|third|1st|2nd|3rd)\b(?=\s+(?:knuckle|joint|digit|phalan)\w*)'
FOOT_PATTERN = r"\b(his|her|their|left|right|both)\s+(?:foot|feet)\b"
ANATOMY_PATTERN = (r'\b(finger\w*|fingernail\w*|thumb\w*|digits?|knuckle\w*|phalan\w*|pink(?:y|ie)\w*'
                   r'|nailbeds?|toes?(?!\s*(?:boards?|kicks?|clips?))|toenails?|wrists?|forearms?|elbows?|clavicles?'
                   r'|scapula\w*|ankles?|knees?|thighs?|hips?|pelvi\w*|groin|buttocks?|abdom\w*|ribs?|spine|spinal'
                   r'|lumbar|sacral|coccy\w*|thoracic|skull|cranial|scalp|forehead|cheeks?|chin|brain|spleen|scrotum'
                   r'|bones?|distal|proximal|tendons?|ligaments?|muscles?|nerves?)\b')
_AMBIG = (r'(?:hands?|arms?|legs?|backs?|heads?|face|shoulders?|necks?|chest|eyes?|ears?|nose|mouth|lips?|teeth'
          r'|tooth|heels?|soles?|palms?|joints?|skin|tissues?|heart|limbs?|trunk|tips?|jaws?|instep)')
AMBIG_CONTEXT_PATTERNS = [
    r"(\b(?:his|her|their|left|right|both|lower|upper|employee's|worker's|victim's)(?:\s+(?:left|right|lower|upper|"
    r"middle|index|ring|little|both))?\s+)" + _AMBIG + r'\b',
    r'\b' + _AMBIG + r'(?=\s+of\s+(?:his|her|their|the\s+employee|the\s+worker)\b)',
    r'(\[MASK\]\s+)' + _AMBIG + r'\b',
    r'\b' + _AMBIG + r'(?=\s+\[MASK\])',
    r'(\b(?:broken|broke)\s+)' + _AMBIG + r'\b',
    r'(\b(?:on|in|to|into|onto)\s+the\s+)' + _AMBIG + r'\b(?!\s+of\s+(?:the|a|an)\b)',
]
NATURE_PATTERN = (r'\b(abrasion\w*|abscess\w*|asphyx\w*|blister\w*|bruis\w*|burns?|burned|concuss\w*'
                  r'|contusion\w*|dislocat\w*|electrocut\w*|enucleat\w*|hemorrhag\w*|herni\w*|lacerat\w*'
                  r'|numb|numbness|paraly\w*|parapleg\w*|quadripleg\w*|punctur\w*|sprain\w*|strains?|swell\w*'
                  r'|swollen|wounds?|whiplash|frostbite|traum\w*|unconscious\w*|consciousness|bleed\w*'
                  r'|bled|pains?|painful|sore|soreness|hurt|gash\w*)\b')
CLINICAL_PATTERN = (r'\b(deglov\w*|avuls\w*|re-?attach\w*|surgery|surgeries|surgical\w*|surgeon\w*|partial\w*|loss'
                    r'|hospital\w*|medical\w*|clinic\w*|doctors?|physicians?|treatments?|stitch\w*|sutur\w*|x-?rays?)\b')
_FUNC = r'(?:the|his|her|their|its|a|an|part|parts|portion|portions|most|all|one|two|three|four|both|of|end|ends|top|half|left|right|several|by|from)'
CONTEXT_VERB_PATTERN = r'\b(?:broke|broken|lost|removed)\b(?=\s+(?:' + _FUNC + r'\s+){0,4}\[MASK\])'
# outcome root list with sever* narrowed so that "severe", "severely" and "severity" stay
NARROW_SEVER_PATTERN = (r'\b(amputat\w*|sever(?:ed|ing|ance|s)?\b|cut\s*off|loss\s*of|decapitat\w*'
                        r'|fractur\w*|hospitaliz\w*|admit\w*|injur\w*|fatal\w*|died|kill\w*)\b')
MASK = '[MASK]'
# extended strict mask (sensitivity on the validation year only): laterality and
# count words beside a masked term, "tip(s) of the" before one, and hand(s) outside tool and equipment compounds
# break words and bone names that the strict mask leaves: they name the injury of
# non-amputation reports; sensitivity on the 2023 validation year only. "broke/broken/breaking" are masked in every
# sense, including the mechanical one, so the sensitivity errs toward removing information
FX_PATTERNS = [
    r"\b(?:break|breaks|breaking|broke|broken)\b",
    r"\b(?:tibia\w*|fibula\w*|femur\w*|femoral|vertebra\w*|humer\w*|ulna\w*|sternum|patella\w*|kneecaps?|collarbones?"
    r"|tailbones?|metacarpal\w*|metatarsal\w*|tarsal\w*|carpal\w*|calcane\w*)\b",
]
EXT_PATTERNS = [
    r"\b(?:left|right|both)\b(?=\s+\[MASK\])",
    r"\b(?:one|two|three|four|five|1|2|3|4|5)\b(?=\s+(?:of\s+(?:his|her|their|the)\s+)?(?:[a-z]+\s+)?\[MASK\])",
    r"\btips?\b(?=\s+of\s+(?:the|a|an|his|her|their)\s+\[MASK\])",
    r"\b" + _AMBIG + r"(?=\s+(?:was|were)\s+(?:\w+\s+)?(?:\[MASK\]|broken|crushed|caught|pinned|struck|cut|smashed|fractured)\b)",
    r"\bhands?\b(?!\s*-|\s+(?:tool|tools|truck|trucks|rail|rails|railing|saw|held|grinder|drill|cart|jack|line|lines|signal|"
    r"signals|winch|crank|brake|level|operated|dug|guard|guards|pallet|controls?)\b)",
]


def load_cohort(csv, fresh=None):
    df = pd.read_csv(csv, low_memory=False)
    if fresh is not None:   # the held-out March to December 2025 part, appended for the test fold only
        fr = pd.read_csv(fresh, low_memory=False)
        missing = [c for c in df.columns if c not in fr.columns]
        if missing:
            raise SystemExit('held-out part lacks columns %s' % missing)
        df = pd.concat([df, fr[list(df.columns)]], ignore_index=True)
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
    return df


def split_index(df, fold=None):
    """fold None or 'primary': train 2015-2022, calibrate 2023, test January 2024 to February 2025.
    'val2022': train 2015-2021, validate 2022 (no test). 'val2023': train 2015-2022, validate 2023 (no test).
    'confirm': train 2015-2023, calibrate January 2024 to February 2025, test = the held-out March to December
    2025 part, which load_cohort appends only when asked."""
    if fold in (None, 'primary'):
        tr = np.where(df.Year < 2023)[0]
        va = np.where(df.Year == 2023)[0]
        te = np.where(df.Year.isin([2024, 2025]) & (df.EventDate <= '2025-02-28'))[0]
    elif fold == 'val2022':
        tr, va, te = np.where(df.Year < 2022)[0], np.where(df.Year == 2022)[0], np.array([], int)
    elif fold == 'val2023':
        tr, va, te = np.where(df.Year < 2023)[0], np.where(df.Year == 2023)[0], np.array([], int)
    elif fold == 'confirm':
        tr = np.where(df.Year < 2024)[0]
        va = np.where((df.Year >= 2024) & (df.EventDate <= '2025-02-28'))[0]
        te = np.where(df.EventDate > '2025-02-28')[0]
    else:
        raise ValueError(fold)
    return tr, va, te


# ---------------------------------------------------------------- text regimes
def _sub(pattern, s, repl=MASK):
    return re.sub(pattern, repl, s, flags=re.I)


def _sentences(t):
    return [x for x in re.split(r'(?<=[.!?])\s+', t) if x.strip()]


def text_variant(raw, name):
    """raw: list of narratives (str). Returns the transformed list."""
    out = []
    for t in raw:
        t = '' if t is None or (isinstance(t, float) and np.isnan(t)) else str(t)
        if name == 'unmasked':
            r = t
        elif name == 'outcome':
            r = _sub(OUTCOME_PATTERN, t)
        elif name == 'outcome_narrowsever':
            r = _sub(NARROW_SEVER_PATTERN, t)
        elif name in ('outcome_sentence', 'strict_sentence'):
            # remove every sentence that holds an outcome placeholder
            o = _sub(OUTCOME_PATTERN, t)
            r = ' '.join(x for x in _sentences(o) if MASK not in x)
            if name == 'strict_sentence':
                r = _strict_extra(r)
        elif name in ('outcome_pre', 'strict_pre'):
            # keep only the text before the first sentence with an outcome placeholder
            o = _sub(OUTCOME_PATTERN, t)
            keep = []
            for x in _sentences(o):
                if MASK in x:
                    break
                keep.append(x)
            r = ' '.join(keep)
            if name == 'strict_pre':
                r = _strict_extra(r)
        else:
            s = _strict_extra(_sub(OUTCOME_PATTERN, t))
            if name == 'strict':
                r = s
            elif name == 'strict_ext':
                r = s
                for _ in range(2):
                    for pat in EXT_PATTERNS:
                        r = _sub(pat, r)
            elif name in ('strict_fx', 'strict_all'):
                r = s
                if name == 'strict_all':
                    for _ in range(2):
                        for pat in EXT_PATTERNS:
                            r = _sub(pat, r)
                for pat in FX_PATTERNS:
                    r = _sub(pat, r)
            elif name == 'strict_delete':
                # outcome, anatomy and clinical terms removed without a placeholder
                r = re.sub(r'\s+', ' ', s.replace(MASK, ' ')).strip()
            else:
                raise ValueError(name)
        out.append(r)
    return out


def _ambig(s):
    for _ in range(2):   # a second pass catches chains such as "[MASK] tip"
        s = re.sub(AMBIG_CONTEXT_PATTERNS[0], r'\1' + MASK, s, flags=re.I)
        s = _sub(AMBIG_CONTEXT_PATTERNS[1], s)
        s = re.sub(AMBIG_CONTEXT_PATTERNS[2], r'\1' + MASK, s, flags=re.I)
        s = _sub(AMBIG_CONTEXT_PATTERNS[3], s)
        s = re.sub(AMBIG_CONTEXT_PATTERNS[4], r'\1' + MASK, s, flags=re.I)
        s = re.sub(AMBIG_CONTEXT_PATTERNS[5], r'\1' + MASK, s, flags=re.I)
    return s


def _strict_extra(s):
    s = _sub(DIGIT_NAME_PATTERN, s)
    s = _sub(ORDINAL_PATTERN, s)
    s = re.sub(FOOT_PATTERN, r'\1 ' + MASK, s, flags=re.I)
    s = _sub(ANATOMY_PATTERN, s)
    s = _ambig(s)
    s = _sub(NATURE_PATTERN, s)
    s = _sub(CLINICAL_PATTERN, s)
    s = _sub(CONTEXT_VERB_PATTERN, s)
    s = _ambig(s)
    s = _sub(CONTEXT_VERB_PATTERN, s)
    return s


TEXT_VARIANTS = ['outcome', 'strict', 'strict_ext', 'strict_fx', 'strict_all', 'strict_delete', 'outcome_sentence', 'outcome_pre',
                 'strict_sentence', 'strict_pre', 'outcome_narrowsever', 'unmasked']


# ---------------------------------------------------------------- attributes
NUMERIC = ['Latitude', 'Longitude', 'Month_sin', 'Month_cos', 'DayOfWeek_sin', 'DayOfWeek_cos',
           'Quarter']


def division(code):
    return code.fillna(-1).astype(int).astype(str).str[0].replace('-', '0').astype(int)


def attributes(df, tr, kind):
    """Returns (matrix, groups) where groups lists (name, width) in column order.
    kind: 'full'   numeric + secondary-source flag + NAICS, Event and Source one-hot
          'intake' numeric + NAICS one-hot (no OSHA-assigned code or flag)
          'none'   no attribute"""
    if kind == 'none':
        return np.zeros((len(df), 0), np.float32), []
    cols, groups = [], []
    X = df[NUMERIC].astype(float).copy()
    for c in ('Latitude', 'Longitude'):
        X[c] = X[c].fillna(X.iloc[tr][c].median())
    num = X.to_numpy()
    names = list(NUMERIC)
    if kind in ('full', 'full_insp', 'full_int'):
        num = np.hstack([num, df[['has_secondary_source']].to_numpy(float)])
        names.append('has_secondary_source')
    if kind == 'full_insp':   # sensitivity: with the inspection flag
        num = np.hstack([num, df[['has_inspection']].to_numpy(float)])
        names.append('has_inspection')
    if kind == 'full_int':    # sensitivity: nominal codes as standardized integers
        num = np.hstack([num, df[['Primary NAICS']].to_numpy(float),
                         division(df['Event']).to_numpy(float)[:, None], division(df['Source']).to_numpy(float)[:, None]])
        names += ['Primary NAICS', 'Event_division', 'Source_division']
    mu, sd = num[tr].mean(0), num[tr].std(0) + 1e-8
    num = (num - mu) / sd
    cols.append(num)
    groups += [(n, 1) for n in names]
    if kind == 'full_int':
        return np.hstack(cols).astype(np.float32), groups
    cats = [('NAICS', df['Primary NAICS'].astype(int))]
    if kind in ('full', 'full_insp'):
        cats += [('Event_division', division(df['Event'])), ('Source_division', division(df['Source']))]
    for name, s in cats:
        counts = s.iloc[tr].value_counts()
        levels = sorted(counts[counts >= 20].index.tolist())
        oh = np.stack([(s == v).to_numpy(float) for v in levels] + [(~s.isin(levels)).to_numpy(float)], 1)
        cols.append(oh)
        groups.append((name, oh.shape[1]))
    return np.hstack(cols).astype(np.float32), groups


def embedding_matrix(E, tr):
    E = E.astype(np.float32)
    mu, sd = E[tr].mean(0), E[tr].std(0) + 1e-6
    return (E - mu) / sd


def build_space(df, emb, attr_kind, tr, permute_seed=None):
    A, groups = attributes(df, tr, attr_kind)
    blocks = list(groups)
    parts = [A]
    if emb is not None:
        Z = embedding_matrix(emb, tr)
        if permute_seed is not None:
            Z = Z[:, np.random.default_rng(permute_seed).permutation(Z.shape[1])]
        parts.append(Z)
        w = Z.shape[1] // 16
        blocks += [('emb_%02d' % k, w) for k in range(16)]
    X = np.hstack(parts).astype(np.float32)
    spans, o = [], 0
    for _, w in blocks:
        spans.append((o, o + w))
        o += w
    n_onehot = sum(w for n, w in groups if w > 1)
    return {'X': X, 'spans': spans, 'blocks': blocks, 'n_attr_cols': A.shape[1],
            'cat_groups': [(n, w) for n, w in groups if w > 1], 'n_numeric_attr': A.shape[1] - n_onehot}


# ---------------------------------------------------------------- metrics and thresholds
def best_f1_thr(p, y):
    from sklearn.metrics import f1_score
    best, thr = -1.0, 0.5
    for t in np.unique(np.quantile(p, np.linspace(0, 1, 801))):
        s = f1_score(y, (p >= t).astype(int), zero_division=0)
        if s > best:
            best, thr = s, float(t)
    return thr, float(best)


def ap(y, p):
    from sklearn.metrics import average_precision_score
    return float(average_precision_score(y, p))


# ---------------------------------------------------------------- search grids (8 each)
def nn_grid(K_values, n, seed):
    grid = {'d_model': [48, 64], 'heads': [4], 'K': K_values, 'hidden': [96, 128],
            'tau': [0.7, 1.0], 'dropout': [0.1, 0.2], 'lr': [1e-3, 5e-4],
            'loss': [['focal', 0.85, 2.0], ['focal', 0.5, 1.0], 'bce', 'bce_pw'],
            'lb': [0.0, 0.01]}
    keys = list(grid)
    allc = [dict(zip(keys, v)) for v in itertools.product(*grid.values())]
    for c in allc:
        if c['K'] == 1:
            c['tau'], c['lb'] = 1.0, 0.0
    uniq = {json.dumps(c, sort_keys=True): c for c in allc}
    allc = list(uniq.values())
    random.Random(seed).shuffle(allc)
    return allc[:n]


def fttransformer_grid():
    g = [dict(d=d, layers=L, dropout=dr, lr=lr, loss=ls)
         for d in (32, 64) for L in (1, 2) for dr in (0.1, 0.2) for lr in (1e-4, 3e-4)
         for ls in ('bce', 'bce_pw')]
    random.Random(3).shuffle(g)
    return g[:BUDGET]


def finetune_grid():
    return [dict(lr=lr, loss=ls, epochs=1 if SMOKE else 4) for lr in (1e-5, 2e-5, 3e-5, 5e-5)
            for ls in ('bce', 'bce_pw')][:BUDGET]


def classic_grid(name):
    G = {
        'XGBoost': [dict(max_depth=d, learning_rate=lr) for d, lr in
                    ((3, 0.1), (4, 0.05), (4, 0.1), (6, 0.03), (6, 0.05), (6, 0.1), (8, 0.05), (8, 0.1))],
        'LightGBM': [dict(num_leaves=nl, learning_rate=lr) for nl in (15, 31, 63, 127) for lr in (0.05, 0.1)],
        'CatBoost': [dict(depth=d, learning_rate=lr) for d in (4, 6, 8, 10) for lr in (0.05, 0.1)],
        'Histogram gradient boosting': [dict(max_leaf_nodes=m, learning_rate=lr) for m in (15, 31, 63, 127)
                              for lr in (0.05, 0.1)],
        'Logistic regression': [dict(C=c) for c in (0.003, 0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0)],
        'Support vector machine (RBF)': [dict(C=c, gamma_scale=g) for c in (0.3, 1.0, 3.0, 10.0) for g in (1.0, 0.5)],
        'Random forest': [dict(max_features=mf, min_samples_leaf=ml) for mf in ('sqrt', 'log2', 0.1, 0.2)
                          for ml in (1, 3)],
        'Extra trees': [dict(max_features=mf, min_samples_leaf=ml) for mf in ('sqrt', 'log2', 0.1, 0.2)
                        for ml in (1, 3)],
        'AdaBoost': [dict(n_estimators=n, learning_rate=lr, depth=d) for n in (100, 300) for lr in (0.5, 1.0)
                     for d in (1, 2)],
        'k-nearest neighbors': [dict(n_neighbors=k, weights=w) for k in (5, 15, 31, 63)
                                for w in ('uniform', 'distance')],
        'TF-IDF logistic regression': [dict(C=c) for c in (0.3, 1.0, 3.0, 10.0, 30.0, 100.0, 0.1, 300.0)],
    }
    return G[name][:BUDGET]


DETERMINISTIC = {'Logistic regression', 'Support vector machine (RBF)', 'k-nearest neighbors', 'AdaBoost',
                 'TF-IDF logistic regression'}
NEURAL = {'MoE on sentence embeddings', 'Single expert on sentence embeddings', 'FT-Transformer', 'Fine-tuned MPNet'}


def make_classic(name, p, seed, n_jobs, gpu):
    from sklearn.linear_model import LogisticRegression
    from sklearn.svm import SVC
    from sklearn.ensemble import (RandomForestClassifier, ExtraTreesClassifier, AdaBoostClassifier,
                                  HistGradientBoostingClassifier)
    from sklearn.tree import DecisionTreeClassifier
    from sklearn.neighbors import KNeighborsClassifier
    if name == 'XGBoost':
        from xgboost import XGBClassifier
        return XGBClassifier(n_estimators=2000, subsample=0.8, colsample_bytree=0.5, eval_metric='aucpr',
                             early_stopping_rounds=100, tree_method='hist',
                             device='cuda' if gpu else 'cpu', random_state=seed, n_jobs=n_jobs, **p)
    if name == 'LightGBM':
        from lightgbm import LGBMClassifier
        return LGBMClassifier(n_estimators=2000, subsample=0.8, subsample_freq=1, colsample_bytree=0.5,
                              random_state=seed, verbose=-1, n_jobs=n_jobs, **p)
    if name == 'CatBoost':
        from catboost import CatBoostClassifier
        return CatBoostClassifier(iterations=3000, od_type='Iter', od_wait=150, eval_metric='AUC', verbose=0,
                                  random_seed=seed, task_type='GPU' if gpu else 'CPU',
                                  thread_count=n_jobs, **({'gpu_ram_part': 0.3} if gpu else {}), **p)
    if name == 'Histogram gradient boosting':
        return HistGradientBoostingClassifier(max_iter=1000, early_stopping=True, validation_fraction=0.1,
                                              random_state=seed, **p)
    if name in ('Logistic regression', 'TF-IDF logistic regression'):
        return LogisticRegression(max_iter=5000, **p)
    if name == 'Support vector machine (RBF)':
        return SVC(kernel='rbf', C=p['C'], gamma='scale')  # gamma rescaled in fit_classic
    if name == 'Random forest':
        return RandomForestClassifier(n_estimators=500, n_jobs=n_jobs, random_state=seed, **p)
    if name == 'Extra trees':
        return ExtraTreesClassifier(n_estimators=500, n_jobs=n_jobs, random_state=seed, **p)
    if name == 'AdaBoost':
        return AdaBoostClassifier(estimator=DecisionTreeClassifier(max_depth=p['depth']),
                                  n_estimators=p['n_estimators'], learning_rate=p['learning_rate'],
                                  random_state=seed)
    if name == 'k-nearest neighbors':
        return KNeighborsClassifier(n_jobs=n_jobs, **p)
    raise ValueError(name)


def fit_classic(name, p, seed, Xtr, ytr, Xv, yv, Xte, n_jobs, gpu):
    clf = make_classic(name, p, seed, n_jobs, gpu)
    if name == 'Support vector machine (RBF)':
        var = Xtr.var() if not hasattr(Xtr, 'toarray') else Xtr.toarray().var()
        clf.set_params(gamma=p['gamma_scale'] / (Xtr.shape[1] * var))
    t0 = time.time()
    if name == 'XGBoost':
        clf.fit(Xtr, ytr, eval_set=[(Xv, yv)], verbose=False)
    elif name == 'LightGBM':
        import lightgbm as lgb
        clf.fit(Xtr, ytr, eval_set=[(Xv, yv)], eval_metric='average_precision',
                callbacks=[lgb.early_stopping(100, verbose=False)])
    elif name == 'CatBoost':
        clf.fit(Xtr, ytr, eval_set=(Xv, yv))
    else:
        clf.fit(Xtr, ytr)
    t_fit = time.time() - t0
    score = (lambda X: clf.decision_function(X)) if name == 'Support vector machine (RBF)' else (lambda X: clf.predict_proba(X)[:, 1])
    pv = score(Xv)
    t1 = time.time()
    pt = score(Xte) if Xte is not None else None
    t_inf = time.time() - t1
    extra = {}
    for attr in ('best_iteration', 'best_iteration_'):
        if hasattr(clf, attr):
            try:
                extra['best_iteration'] = int(getattr(clf, attr))
            except Exception:
                pass
    if name == 'CatBoost':
        extra['best_iteration'] = int(clf.get_best_iteration())
    return pv, pt, {'fit_seconds': t_fit, 'test_inference_seconds': t_inf, **extra}
