"""
Description of the partitions (training 2015 to 2023, calibration January 2024 to February 2025, test March to December
2025): division shares of Event and Source, codes absent from 2015 to 2022 by year, placeholder shares and narrative
length, missing coordinates and industry levels. Writes outputs/partitions.json. Usage: python analysis/partitions.py
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
RES = os.path.join(ROOT, 'outputs')
FRESH = os.path.join(ROOT, 'data', 'test_mar_dec2025.csv')
sys.path.insert(0, os.path.join(ROOT, 'models'))
import cohort as L  # noqa: E402

PARTS = ('training', 'calibration', 'test')


def build():
    df = L.load_cohort(os.path.join(ROOT, 'data', 'cohort_2015_feb2025.csv.gz'), fresh=FRESH)
    idx = dict(zip(PARTS, L.split_index(df, 'confirm')))
    y = df.y.values
    out = {'n': {p: int(len(i)) for p, i in idx.items()}, 'amp': {p: int(y[i].sum()) for p, i in idx.items()}}

    # division shares (all reports and amputations) and total variation distance, training against test
    div = {}
    for col in ('Event', 'Source'):
        d = L.division(df[col])
        div[col] = {'all': {}, 'amputation': {}}
        for p, i in idx.items():
            div[col]['all'][p] = d.iloc[i].value_counts(normalize=True).sort_index().round(6).to_dict()
            ia = i[y[i] == 1]
            div[col]['amputation'][p] = d.iloc[ia].value_counts(normalize=True).sort_index().round(6).to_dict()
        for grp in ('all', 'amputation'):
            a, b = div[col][grp]['training'], div[col][grp]['test']
            keys = set(a) | set(b)
            div[col]['tvd_%s' % grp] = round(0.5 * sum(abs(a.get(k, 0) - b.get(k, 0)) for k in keys), 4)
    out['divisions'] = {c: {g: {p: {str(k): v for k, v in div[c][g][p].items()} for p in PARTS}
                            for g in ('all', 'amputation')} | {k: v for k, v in div[c].items() if k.startswith('tvd')}
                        for c in div}

    # full codes absent from 2015 to 2022, by year of event
    base = df.Year <= 2022
    absent = {}
    for col in ('Event', 'Source', 'Nature', 'Part of Body'):
        known = set(df.loc[base, col].dropna().astype(int))
        absent[col] = {}
        for yr in (2023, 2024, 2025):
            v = df.loc[df.Year == yr, col].dropna().astype(int)
            absent[col][str(yr)] = round(float((~v.isin(known)).mean()), 4)
    out['codes_absent'] = absent

    # placeholder shares and narrative length by partition
    raw = df['Final Narrative'].fillna('').astype(str).tolist()
    masks = {name: np.array(['[MASK]' in t for t in L.text_variant(raw, name)]) for name in ('outcome', 'strict')}
    words = np.array([len(t.split()) for t in raw])
    ph = {}
    for name, m in masks.items():
        ph[name] = {'all_n': int(m.sum()), 'all_pct': round(100 * float(m.mean()), 1)}
        for p, i in idx.items():
            ph[name][p] = {'amputation': round(100 * float(m[i][y[i] == 1].mean()), 1),
                           'other': round(100 * float(m[i][y[i] == 0].mean()), 1)}
    out['placeholder'] = ph
    out['mean_words'] = {p: round(float(words[i].mean()), 1) for p, i in idx.items()}
    out['missing_coordinates'] = int(df[['Latitude', 'Longitude']].isna().any(axis=1).sum())
    naics = df['Primary NAICS'].iloc[idx['training']].dropna().astype(int).astype(str)
    vc = naics.value_counts()
    out['naics_levels'] = {'codes_with_20': int((vc >= 20).sum()), 'pooled_codes': int((vc < 20).sum())}

    json.dump(out, open(os.path.join(RES, 'partitions.json'), 'w', encoding='utf-8'), indent=1, ensure_ascii=False)
    return out


if __name__ == '__main__':
    o = build()
    print(json.dumps(o, indent=1)[:4000])
