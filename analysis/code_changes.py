"""
Share of the codes of each coded field that do not occur in 2015-2022, by year. Writes outputs/code_changes.json.
Usage: python analysis/code_changes.py
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, 'models'))
import cohort as L  # noqa: E402

df = L.load_cohort(os.path.join(ROOT, 'data', 'cohort_2015_feb2025.csv.gz'))
out = {}
for col in ('Event', 'Source', 'Nature', 'Part of Body'):
    seen = set(df.loc[df.Year <= 2022, col].dropna().astype(int))
    out[col] = {int(y): float((~g[col].dropna().astype(int).isin(seen)).mean()) for y, g in df[df.Year >= 2019].groupby('Year')}
json.dump(out, open(os.path.join(ROOT, 'outputs', 'code_changes.json'), 'w'), indent=1)
print(json.dumps(out, indent=1))
