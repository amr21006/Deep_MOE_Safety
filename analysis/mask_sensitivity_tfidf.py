"""
Sensitivity of the TF-IDF baseline to the extended strict mask on the 2023 validation year (development data only):
trained on 2015-2022 with the configuration selected on 2023 (C = 10), scored on 2023, strict mask against the
extended mask (cohort EXT_PATTERNS). Writes outputs/mask_sensitivity_tfidf.json.
Usage: python analysis/mask_sensitivity_tfidf.py
"""
import json
import os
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

OUT = os.path.join(ROOT, 'outputs', 'mask_sensitivity_tfidf.json')


def main():
    df = L.load_cohort(os.path.join(ROOT, 'data', 'cohort_2015_feb2025.csv.gz'))
    tr, va, _ = L.split_index(df, 'val2023')
    y = df['y'].to_numpy()
    raw = df['Final Narrative'].fillna('').astype(str).tolist()
    A, _ = L.attributes(df, tr, 'intake')
    out = {}
    for v in ('strict', 'strict_ext', 'strict_fx', 'strict_all'):
        texts = np.array(L.text_variant(raw, v), dtype=object)
        vec = TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_df=0.9, sublinear_tf=True, max_features=50000,
                              token_pattern=r'(?u)\b\w\w+\b|\[MASK\]')
        vec.fit(texts[tr])
        X = sparse.hstack([vec.transform(texts), sparse.csr_matrix(A)]).tocsr()
        m = LogisticRegression(max_iter=5000, C=10.0).fit(X[tr], y[tr])
        p = m.predict_proba(X[va])[:, 1]
        masked = np.array(['[MASK]' in t for t in texts])
        out[v] = {'val2023_AP': round(float(ap(y[va], p)), 4),
                  'mask_tokens_per_narrative': round(float(np.mean([t.count('[MASK]') for t in texts])), 2)}
        print(v, out[v])
    import re
    dev = (df.EventDate < '2025-03-01').to_numpy()
    st = L.text_variant(raw, 'strict')
    pat = re.compile('|'.join(L.FX_PATTERNS), re.I)
    has = np.array([bool(pat.search(t)) for t in st])
    out['fx_words_share_development'] = {'other': round(float(has[dev & (y == 0)].mean()), 4),
                                         'amputation': round(float(has[dev & (y == 1)].mean()), 4),
                                         'other_n': int(has[dev & (y == 0)].sum()), 'amputation_n': int(has[dev & (y == 1)].sum())}
    out['difference_ext_minus_strict'] = round(out['strict_ext']['val2023_AP'] - out['strict']['val2023_AP'], 4)
    json.dump(out, open(OUT, 'w'), indent=1)
    print(out)


if __name__ == '__main__':
    main()
