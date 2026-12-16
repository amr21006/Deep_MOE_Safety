"""
Gate of Deep MoE on the test partition, averaged over the five networks: reports led by each expert, mean weight of each
expert by outcome, and Cramer's V between the leading expert and the label, the Event division and the Source division.
Writes outputs/routing.json. Usage: python analysis/routing.py
"""
import json
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, 'models'))
import cohort as L  # noqa: E402


def cramers_v(a, b):
    t = pd.crosstab(a, b).to_numpy()
    chi2 = chi2_contingency(t, correction=False)[0]
    return float(np.sqrt(chi2 / (t.sum() * (min(t.shape) - 1))))


def main():
    z = np.load(os.path.join(ROOT, 'scores', 'deep_moe', 'run__deep_moe__confirm.npz'))
    df = L.load_cohort(os.path.join(ROOT, 'data', 'cohort_2015_feb2025.csv.gz'),
                       fresh=os.path.join(ROOT, 'data', 'test_mar_dec2025.csv'))
    te = L.split_index(df, 'confirm')[2]
    g, y, lead = z['gate_test'], z['yte'], z['gate_test'].argmax(1)
    assert (df['ID'].to_numpy()[te].astype(str) == z['te_ids'].astype(str)).all()
    ev, so = (L.division(df[c]).to_numpy()[te] for c in ('Event', 'Source'))
    amp, k = y == 1, range(g.shape[1])
    out = {'lead_counts_amputation': [int((lead[amp] == i).sum()) for i in k],
           'lead_counts_other': [int((lead[~amp] == i).sum()) for i in k],
           'mean_weight_amputation': g[amp].mean(0).tolist(), 'mean_weight_other': g[~amp].mean(0).tolist(),
           'cramers_v_label': cramers_v(lead, y), 'cramers_v_event': cramers_v(lead, ev), 'cramers_v_source': cramers_v(lead, so),
           'cramers_v_event_within_amputation': cramers_v(lead[amp], ev[amp])}
    json.dump(out, open(os.path.join(ROOT, 'outputs', 'routing.json'), 'w'), indent=1)
    print(json.dumps(out, indent=1))


if __name__ == '__main__':
    main()
