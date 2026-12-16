"""
Effect of the broad outcome root sever*, which also removes "severe" and "severely": counts of the affected development
narratives and the TF-IDF baseline on the 2023 validation year under the outcome mask with the broad and with the
narrowed root (cohort text variants 'outcome' and 'outcome_narrowsever'), on the narrative alone and with the intake
attributes. Same vectorizer and configuration (C = 10) as mask_sensitivity_tfidf.py. Development data only. Writes outputs/mask_root.json.
Usage: python analysis/mask_root.py
"""
import json
import os
import re
import sys

import numpy as np
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score as ap

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, 'models'))
import cohort as L  # noqa: E402

OUT = os.path.join(ROOT, 'outputs', 'mask_root.json')
KEYS = {'outcome': 'outcome mask (root sever\\w*)',
        'outcome_narrowsever': 'outcome mask with the narrow root sever(ed|ing|ance|s), which keeps severe, severely and severity'}


def main():
    df = L.load_cohort(os.path.join(ROOT, 'data', 'cohort_2015_feb2025.csv.gz'))
    tr, va, _ = L.split_index(df, 'val2023')
    y = df['y'].to_numpy()
    raw = df['Final Narrative'].fillna('').astype(str).tolist()
    A, _ = L.attributes(df, tr, 'intake')
    res, res_att = {}, {}
    for v, key in KEYS.items():
        texts = np.array(L.text_variant(raw, v), dtype=object)
        vec = TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_df=0.9, sublinear_tf=True, max_features=50000,
                              token_pattern=r'(?u)\b\w\w+\b|\[MASK\]').fit(texts[tr])
        W = vec.transform(texts)
        for X, store in ((W.tocsr(), res), (sparse.hstack([W, sparse.csr_matrix(A)]).tocsr(), res_att)):
            m = LogisticRegression(max_iter=5000, C=10.0).fit(X[tr], y[tr])
            store[key] = round(float(ap(y[va], m.predict_proba(X[va])[:, 1])), 4)
    hit = np.array([bool(re.search(r'\bsevere(?:ly)?\b', t, re.I)) for t in raw])
    a, b = (res[k] for k in KEYS.values())
    out = {'data': 'development years only', 'n_narratives': len(raw), 'n_severe_or_severely': int(hit.sum()),
           'pct': round(100 * float(hit.mean()), 1), 'amputation_share_among_them': round(float(y[hit].mean()), 2),
           'amputation_share_overall': round(float(y.mean()), 3), 'tfidf_lr_val2023_AP': res,
           'tfidf_lr_with_attributes_val2023_AP': res_att, 'difference': round(b - a, 4),
           'script': 'mask_root.py'}
    json.dump(out, open(OUT, 'w'), indent=1)
    print(json.dumps(out, indent=1))


if __name__ == '__main__':
    main()
