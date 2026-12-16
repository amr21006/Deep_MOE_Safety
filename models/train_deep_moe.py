"""
Trains and scores the Deep MoE models of one settings file: five (or three) networks per model, whose predicted
probabilities are averaged. Usage: python models/train_deep_moe.py models/settings/deep_moe.json
Writes scores/<settings name>/run__<model>__<fold>.npz (labels, averaged and per-seed scores, averaged gate weights) and
.json (configuration and run record). Needs a GPU.
"""
import json
import os
import sys

import numpy as np
from sklearn.metrics import average_precision_score

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import cohort as L  # noqa: E402
import deep_moe as M  # noqa: E402


def main(path):
    from transformers import AutoTokenizer
    job = json.load(open(path))
    out = os.path.join(ROOT, 'scores', os.path.splitext(os.path.basename(path))[0])
    os.makedirs(out, exist_ok=True)
    df = L.load_cohort(os.path.join(ROOT, job['csv']), fresh=os.path.join(ROOT, job['fresh']) if job.get('fresh') else None)
    y, raw = df['y'].to_numpy(), df['Final Narrative'].fillna('').astype(str).tolist()
    tok = AutoTokenizer.from_pretrained(M.MODEL_ID)
    for fold in job['folds']:
        tr, va, te = L.split_index(df, fold)
        te = te if fold == 'confirm' else None
        for t in job['models']:
            cfg = t['cfg']
            enc = tok(L.text_variant(raw, cfg.get('text', 'strict')), padding='max_length', truncation=True, max_length=128,
                      return_tensors='pt')
            if cfg.get('attrs', 'intake') == 'none':        # one constant column, which carries no information
                A, spans = np.zeros((len(df), 1), np.float32), [(0, 1)]
            else:
                A, groups = L.attributes(df, tr, 'intake')
                ends = np.cumsum([w for _, w in groups])
                spans = [(int(e - w), int(e)) for e, (_, w) in zip(ends, groups)]
            data = {'ids': enc['input_ids'], 'att': enc['attention_mask'], 'A': A, 'attr_spans': spans, 'y': y}
            runs = [M.train(cfg, data, tr, va, te, seed=s) for s in job['seeds']]
            PV = np.array([r[0] for r in runs])
            store = {'yv': y[va], 'pv': PV.mean(0), 'PV': PV}
            if te is not None:
                PT = np.array([r[1] for r in runs])
                store.update({'yte': y[te], 'pt': PT.mean(0), 'PT': PT, 'te_ids': df['ID'].to_numpy()[te]})
                if runs[0][2] is not None:
                    store['gate_test'] = np.mean([r[2] for r in runs], 0)
            stem = os.path.join(out, 'run__%s__%s' % (t['name'], fold))
            np.savez_compressed(stem + '.npz', **store)
            json.dump({'name': t['name'], 'fold': fold, 'cfg': cfg, 'val_AP': float(average_precision_score(y[va], store['pv'])),
                       'seed_info': [r[4] for r in runs]}, open(stem + '.json', 'w'), indent=1)


if __name__ == '__main__':
    main(sys.argv[1])
