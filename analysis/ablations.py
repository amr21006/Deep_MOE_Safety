"""
Ablations on the held-out March to December 2025 reports: test PR AUC of Deep MoE (three seeds, 42, 101 and
2024) and of the TF-IDF baseline under each regime, with paired bootstrap differences (2,000 resamples, seed 0) from
the primary regime. Deep MoE differences are given against the primary regime averaged over the same three seeds
(equal ensemble size) and, for reference, against the five-seed primary. Reads the stored per-seed test scores; no
model is trained. Writes outputs/ablations.json.
Usage: python analysis/ablations.py
"""
import glob
import json
import os

import numpy as np
from sklearn.metrics import average_precision_score as ap

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
RES = os.path.join(ROOT, 'scores')
OUT = os.path.join(ROOT, 'outputs', 'ablations.json')
REGIMES = ['strict_delete', 'strict_pre', 'outcome', 'text_only']


def one(pattern):
    hits = glob.glob(os.path.join(RES, '*', pattern))
    assert len(hits) == 1, (pattern, hits)
    return np.load(hits[0])


def boot(y, a, b, n=2000):
    rng = np.random.default_rng(0)
    d = []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        if y[i].sum() == 0:
            continue
        d.append(ap(y[i], a[i]) - ap(y[i], b[i]))
    return [round(float(np.percentile(d, 2.5)), 4), round(float(np.percentile(d, 97.5)), 4)]


def main():
    prim = one('run__deep_moe__confirm.npz')
    y = prim['yte']
    p5 = prim['PT'].mean(0)
    p3 = prim['PT'][:3].mean(0)          # seeds 42, 101 and 2024, the seeds of the ablation runs
    out = {'note': ('held-out test March-December 2025; Deep MoE ablations average seeds 42, 101 and 2024; the primary '
                    'regime is given for the same three seeds (equal ensemble size) and for five seeds; TF-IDF is '
                    'deterministic; paired bootstrap 2,000 resamples, seed 0'),
           'results': {'MoE on sentence embeddings': {'strict_intake': round(float(ap(y, p5)), 4),
                                    'strict_intake_3seed': round(float(ap(y, p3)), 4)},
                       'TF-IDF logistic regression': {}}}
    D = out['results']['MoE on sentence embeddings']
    for r in REGIMES:
        z = one('run__abl_%s__confirm.npz' % r)
        assert (z['yte'] == y).all()
        pa = z['PT'].mean(0)
        D[r] = {'PR_AUC': round(float(ap(y, pa)), 4), 'seeds': int(len(z['PT'])),
                'diff_vs_primary_3seed': round(float(ap(y, pa) - ap(y, p3)), 4), 'CI95_3seed': boot(y, pa, p3),
                'diff_vs_primary': round(float(ap(y, pa) - ap(y, p5)), 4), 'CI95': boot(y, pa, p5)}
    tz = one('confirm__TF-IDF_logistic_regression.npz')
    pt = tz['pt']
    T = out['results']['TF-IDF logistic regression']
    T['strict_intake'] = round(float(ap(y, pt)), 4)
    names = {'strict_delete': 'strict_delete', 'strict_pre': 'strict_pre', 'outcome': 'outcome', 'text_only': 'text_only'}
    for r in REGIMES:
        hits = glob.glob(os.path.join(RES, '*', 'confirmabl_%s__TF-IDF*.npz' % names[r]))
        assert len(hits) == 1, (r, hits)
        z = np.load(hits[0])
        assert (z['yte'] == y).all()
        pa = z['pt']
        T[r] = {'PR_AUC': round(float(ap(y, pa)), 4), 'seeds': 1, 'diff_vs_primary': round(float(ap(y, pa) - ap(y, pt)), 4),
                'CI95': boot(y, pa, pt)}
    json.dump(out, open(OUT, 'w'), indent=1)
    print(json.dumps(out, indent=1))


if __name__ == '__main__':
    main()
