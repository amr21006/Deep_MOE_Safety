"""
Calibration of the Deep MoE probabilities on the test partition (mean predicted probability against prevalence, slope and
intercept of a logistic recalibration on the log-odds). Reads the stored seed-averaged scores; no model is fitted to new data.
Writes outputs/calibration.json. Usage: python analysis/calibration.py
"""
import json
import os

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)

RES = os.path.join(ROOT, 'outputs')


def recal(y, p):
    q = np.clip(p.astype(float), 1e-6, 1 - 1e-6)
    x = np.log(q / (1 - q)).reshape(-1, 1)
    m = LogisticRegression(C=1e9, max_iter=10000).fit(x, y)
    return float(m.coef_[0, 0]), float(m.intercept_[0])


def main():
    z = np.load(os.path.join(ROOT, 'scores', 'deep_moe', 'run__deep_moe__confirm.npz'))
    y, p = z['yte'], z['pt']
    s, i = recal(y, p)
    c = json.load(open(os.path.join(RES, 'comparison.json')))['models']['Deep MoE']['brier_test']
    assert abs(brier_score_loss(y, p) - c) < 1e-6
    out = {'deep_moe_test': {'mean_predicted': float(p.mean()), 'prevalence': float(y.mean()), 'slope': s, 'intercept': i}}
    json.dump(out, open(os.path.join(RES, 'calibration.json'), 'w'), indent=1)
    print(json.dumps(out, indent=1))


if __name__ == '__main__':
    main()
