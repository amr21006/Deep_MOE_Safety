"""
High-purity coverage of the attributes other than the coded fields (industry code, site location cell, month, weekday,
quarter, inspection flag, secondary-source flag): the share of 2015-2022 training amputations carrying a value of training
purity 0.90 or higher with support of at least 20 records, the same definition as screen_words.coded_purity_coverage.
Development data only. Writes outputs/coverage.json. Usage: python analysis/coverage.py
"""
import json
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, 'models'))
import cohort as L  # noqa: E402

OUT = os.path.join(ROOT, 'outputs', 'coverage.json')


def main():
    df = L.load_cohort(os.path.join(ROOT, 'data', 'cohort_2015_feb2025.csv.gz'))
    y = df['y'].to_numpy()
    tr = np.where(df.Year < 2023)[0]
    cols = {'Primary NAICS': df['Primary NAICS'].astype(str),
            'Site location (1-degree cell)': (np.floor(df['Latitude'].fillna(-999)).astype(int).astype(str) + '_'
                                              + np.floor(df['Longitude'].fillna(-999)).astype(int).astype(str)),
            'Month': df['EventDate'].dt.month.astype(str), 'Weekday': df['EventDate'].dt.dayofweek.astype(str),
            'Quarter': df['Quarter'].astype(str), 'Inspection flag': df['has_inspection'].astype(str),
            'Secondary-source flag': df['has_secondary_source'].astype(str)}
    out = {}
    for name, s in cols.items():
        g = pd.DataFrame({'c': s.iloc[tr].to_numpy(), 'y': y[tr]}).groupby('c')['y'].agg(['mean', 'size'])
        hp = g[(g['size'] >= 20) & (g['mean'] >= 0.90)].index
        out[name] = {'high_purity_values': int(len(hp)),
                     'high_purity_coverage_train_amputations': float(pd.Series(s.iloc[tr].to_numpy())[y[tr] == 1].isin(hp).mean()),
                     'max_purity_support20': float(g[g['size'] >= 20]['mean'].max())}
    json.dump(out, open(OUT, 'w'), indent=1)
    print(json.dumps(out, indent=1))


if __name__ == '__main__':
    main()
