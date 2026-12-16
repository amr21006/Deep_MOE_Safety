"""
Lookup screen of narrative vocabulary, and the same purity-coverage measure for coded fields and vocabulary.

Candidate values (binary unigram and bigram indicators with a support of at least 20 training narratives) are ranked by
amputation purity in 2015-2022 and added while the training F1 of the union rule rises; a candidate that does not raise it
is skipped. The rule is then applied to 2023 without fitting. Also reported: single n-grams ranked by training F1, and
the share of training amputations covered by values of purity 0.90 or higher.
Writes outputs/screen_words.json. Usage: python analysis/screen_words.py
"""
import json
import os
import re
import sys

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics import confusion_matrix, f1_score, precision_score, recall_score

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, 'models'))
import cohort as L  # noqa: E402

OUT = os.path.join(ROOT, 'outputs')
LEX = r'\b(finger\w*|thumb\w*|digit\w*|tips?|knuckle\w*|toes?|hands?|phalan\w*|pink(?:y|ie)\w*)\b'


def rule_metrics(yv, pred):
    tn, fp, fn, tp = confusion_matrix(yv, pred, labels=[0, 1]).ravel()
    return {'F1_2023': float(f1_score(yv, pred, zero_division=0)),
            'precision_2023': float(precision_score(yv, pred, zero_division=0)),
            'recall_2023': float(recall_score(yv, pred, zero_division=0)), 'TP': int(tp), 'FP': int(fp), 'FN': int(fn)}


def screen(texts, y, tr, va, max_candidates=3000):
    t = pd.Series(texts).str.replace(r'\[MASK\]', ' maskplaceholder ', regex=True)
    cv = CountVectorizer(binary=True, ngram_range=(1, 2), min_df=20, lowercase=True,
                         token_pattern=r'(?u)\b[a-zA-Z][a-zA-Z]+\b')
    A_tr = cv.fit_transform(t[tr]).tocsc()
    A_va = cv.transform(t[va]).tocsc()
    vocab = np.array(cv.get_feature_names_out())
    ytr, yv = y[tr], y[va]
    pos = np.asarray(A_tr[ytr == 1].sum(0)).ravel()
    tot = np.asarray(A_tr.sum(0)).ravel()
    purity = pos / np.maximum(tot, 1)
    order = np.argsort(-purity, kind='stable')
    cur = np.zeros(len(tr), bool)
    best, chosen = 0.0, []
    for j in order[:max_candidates]:
        trial = cur | (A_tr[:, j].toarray().ravel() > 0)
        f = f1_score(ytr, trial.astype(int), zero_division=0)
        if f > best:
            cur, best = trial, f
            chosen.append(int(j))
    pred = (np.asarray(A_va[:, chosen].sum(1)).ravel() > 0).astype(int) if chosen else np.zeros(len(va), int)
    # single n-grams ranked by training F1
    P = ytr.sum()
    prec = pos / np.maximum(tot, 1)
    rec = pos / P
    f_tr = np.where(prec + rec > 0, 2 * prec * rec / np.maximum(prec + rec, 1e-12), 0)
    top = []
    for j in np.argsort(-f_tr)[:10]:
        pj = (A_va[:, j].toarray().ravel() > 0).astype(int)
        top.append({'ngram': str(vocab[j]), 'train_F1': float(f_tr[j]), 'train_purity': float(purity[j]),
                    **rule_metrics(yv, pj)})
    hp = purity >= 0.90
    cover = (np.asarray(A_tr[:, np.where(hp)[0]].sum(1)).ravel() > 0) if hp.any() else np.zeros(len(tr), bool)
    cover_va = (np.asarray(A_va[:, np.where(hp)[0]].sum(1)).ravel() > 0).astype(int) if hp.any() else np.zeros(len(va), int)
    return {'vocabulary': int(len(vocab)),
            'greedy_rule': {'ngrams_selected': int(len(chosen)), 'first_ngrams': [str(vocab[j]) for j in chosen[:20]],
                            'train_F1': float(best), **rule_metrics(yv, pred)},
            'top_single_by_train_F1': top,
            'high_purity_ngrams': int(hp.sum()),
            'high_purity_coverage_train_amputations': float(cover[ytr == 1].mean()),
            'high_purity_rule_2023': rule_metrics(yv, cover_va)}


def coded_purity_coverage(df, tr, va, y):
    out = {}
    for col in ('Nature', 'Part of Body', 'Event', 'Source'):
        for level in ('full', 'division'):
            s = df[col] if level == 'full' else L.division(df[col])
            g = pd.DataFrame({'c': s.iloc[tr].to_numpy(), 'y': y[tr]}).groupby('c')['y'].agg(['mean', 'size'])
            hp = g[(g['size'] >= 20) & (g['mean'] >= 0.90)].index
            cov = float(pd.Series(s.iloc[tr].to_numpy())[y[tr] == 1].isin(hp).mean())
            pred = s.iloc[va].isin(hp).astype(int).to_numpy()
            out['%s (%s)' % (col, level)] = {'high_purity_codes': int(len(hp)),
                                             'high_purity_coverage_train_amputations': cov,
                                             'high_purity_rule_2023': rule_metrics(y[va], pred)}
    return out


def main():
    df = L.load_cohort(os.path.join(ROOT, 'data', 'cohort_2015_feb2025.csv.gz'))
    y = df['y'].to_numpy()
    tr, va, te = L.split_index(df)
    raw = df['Final Narrative'].fillna('').astype(str).tolist()
    res = {'trivial_all_positive_F1_2023': float(f1_score(y[va], np.ones(len(va), int)))}
    for v in ('unmasked', 'outcome', 'strict', 'strict_delete', 'outcome_sentence', 'strict_sentence', 'outcome_pre', 'strict_pre'):
        res[v] = screen(L.text_variant(raw, v), y, tr, va)
        g = res[v]['greedy_rule']
        print('%-9s greedy n=%d F1=%.3f P=%.3f R=%.3f | high-purity cover %.3f F1 %.3f | top %s'
              % (v, g['ngrams_selected'], g['F1_2023'], g['precision_2023'], g['recall_2023'],
                 res[v]['high_purity_coverage_train_amputations'], res[v]['high_purity_rule_2023']['F1_2023'],
                 [(x['ngram'], round(x['F1_2023'], 3)) for x in res[v]['top_single_by_train_F1'][:5]]), flush=True)
    for v in ('outcome', 'strict'):     # a rule on the mere presence of the placeholder
        has = np.array(['[MASK]' in t for t in L.text_variant(raw, v)])
        res[v]['placeholder_rule'] = {'amputation_share': float(has[y == 1].mean()), 'other_share': float(has[y == 0].mean()),
                                      'F1_2023': float(f1_score(y[va], has[va].astype(int), zero_division=0)), 'n_any': int(has.sum())}
    for v in ('outcome', 'strict'):
        lex = pd.Series(L.text_variant(raw, v)).str.contains(LEX, flags=re.I, regex=True).astype(int).to_numpy()
        res[v]['body_part_lexicon_rule'] = {'pattern': LEX, **rule_metrics(y[va], lex[va]),
                                            'share_amputation_all': float(lex[y == 1].mean()),
                                            'share_other_all': float(lex[y == 0].mean())}
        print(v, 'lexicon', res[v]['body_part_lexicon_rule']['F1_2023'])
    res['coded_purity_coverage'] = coded_purity_coverage(df, tr, va, y)
    for k, v in res['coded_purity_coverage'].items():
        print('%-26s hp codes %d cover %.3f F1 %.3f' % (k, v['high_purity_codes'], v['high_purity_coverage_train_amputations'],
                                                       v['high_purity_rule_2023']['F1_2023']))
    json.dump(res, open(os.path.join(OUT, 'screen_words.json'), 'w'), indent=1)


if __name__ == '__main__':
    main()
