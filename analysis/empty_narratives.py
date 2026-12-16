"""
Share of narratives that the ablation 'sentences before the first that names the outcome' (strict_pre) leaves empty, by
class and partition: a count of input text, no model is scored. Writes
outputs/empty_narratives.json. Usage: python analysis/empty_narratives.py
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, 'models'))
import cohort as L  # noqa: E402

OUT = os.path.join(ROOT, 'outputs', 'empty_narratives.json')


def main():
    dev = L.load_cohort(os.path.join(ROOT, 'data', 'cohort_2015_feb2025.csv.gz'))
    import pandas as pd
    fresh = L.load_cohort(os.path.join(ROOT, 'data', 'cohort_2015_feb2025.csv.gz'), fresh=os.path.join(ROOT, 'data', 'test_mar_dec2025.csv'))
    test = fresh[fresh.EventDate >= '2025-03-01']
    out = {}
    for name, d in (('development_to_feb2025', dev[dev.EventDate < '2025-03-01']), ('test_mar_dec2025', test)):
        t = L.text_variant(d['Final Narrative'].fillna('').astype(str).tolist(), 'strict_pre')
        empty = np.array([len(x.split()) == 0 for x in t]); y = d['y'].to_numpy()
        out[name] = {'n': int(len(d)), 'empty_amputation': round(float(empty[y == 1].mean()), 4),
                     'empty_other': round(float(empty[y == 0].mean()), 4)}
    json.dump(out, open(OUT, 'w'), indent=1)
    print(out)


if __name__ == '__main__':
    main()
