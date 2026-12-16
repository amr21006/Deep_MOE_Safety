"""
Trains and scores the benchmark learners of one settings file with the configuration given there.
Usage: python models/train_benchmarks.py models/settings/benchmarks.json ["learner name" ...]
Writes scores/<settings name>/<task>__<learner>.npz (labels, averaged and per-seed scores) and .json. The neural learners
need a GPU; learners that read the sentence embedding use frozen all-mpnet-base-v2 vectors, computed once into
embeddings/.
"""
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import cohort as L  # noqa: E402

EMB = os.path.join(ROOT, 'embeddings', 'strict.npy')
TEXT_ONLY = ('Fine-tuned MPNet', 'TF-IDF logistic regression')      # these read the words, not the sentence embedding


def embed(texts):
    import torch
    import torch.nn.functional as F
    from transformers import AutoModel, AutoTokenizer
    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    name = 'sentence-transformers/all-mpnet-base-v2'
    tok, m = AutoTokenizer.from_pretrained(name), AutoModel.from_pretrained(name).to(dev).eval()
    order, E = np.argsort([len(x) for x in texts]), np.zeros((len(texts), m.config.hidden_size), np.float32)
    for s in range(0, len(texts), 64):
        i = order[s:s + 64]
        t = tok([texts[j] for j in i], padding=True, truncation=True, max_length=128, return_tensors='pt').to(dev)
        with torch.no_grad():
            h = m(**t).last_hidden_state.float()
        k = t['attention_mask'].unsqueeze(-1).float()
        E[i] = F.normalize((h * k).sum(1) / k.sum(1).clamp(min=1e-9), p=2, dim=1).cpu().numpy()
    return E.astype(np.float16)


def fit_classic(name, cfg, seed, X, y, tr, va, te):
    clf = L.make_classic(name, cfg, seed, os.cpu_count() or 2, False)
    if name == 'Support vector machine (RBF)':
        clf.set_params(gamma=cfg['gamma_scale'] / (X.shape[1] * X[tr].var()))
    t0 = time.time()
    if name == 'XGBoost':
        clf.fit(X[tr], y[tr], eval_set=[(X[va], y[va])], verbose=False)
    elif name == 'LightGBM':
        import lightgbm as lgb
        clf.fit(X[tr], y[tr], eval_set=[(X[va], y[va])], eval_metric='average_precision',
                callbacks=[lgb.early_stopping(100, verbose=False)])
    elif name == 'CatBoost':
        clf.fit(X[tr], y[tr], eval_set=(X[va], y[va]))
    else:
        clf.fit(X[tr], y[tr])
    score = clf.decision_function if name == 'Support vector machine (RBF)' else (lambda Z: clf.predict_proba(Z)[:, 1])
    return score(X[va]), score(X[te]), {'train_seconds': time.time() - t0}


def main(path, only):
    job = json.load(open(path))
    out = os.path.join(ROOT, 'scores', os.path.splitext(os.path.basename(path))[0])
    os.makedirs(out, exist_ok=True)
    df = L.load_cohort(os.path.join(ROOT, job['csv']), fresh=os.path.join(ROOT, job['fresh']))
    y, texts = df['y'].to_numpy(), L.text_variant(df['Final Narrative'].fillna('').astype(str).tolist(), 'strict')
    for task in job['tasks']:
        tr, va, te = L.split_index(df, task['fold'])
        A, _ = L.attributes(df, tr, task['attrs'])
        names = [f for f in task['families'] if not only or f in only]
        space = None
        if any(f not in TEXT_ONLY for f in names):
            if not os.path.exists(EMB):
                os.makedirs(os.path.dirname(EMB), exist_ok=True)
                np.save(EMB, embed(texts))
            space = L.build_space(df, np.load(EMB), task['attrs'], tr)
        for name in names:
            cfg, PV, PT, INFO = task['frozen_configs'][name], [], [], []
            for sd in ([L.SEEDS[0]] if name in L.DETERMINISTIC else L.SEEDS):
                if name in L.NEURAL:
                    import neural_benchmarks as N
                    if name == 'Fine-tuned MPNet':
                        pv, ex, _, _, info = N.train_finetune(cfg, texts, A, tr, va, y, {'test': te}, seed=sd)
                    else:
                        X = space['X']
                        pv, ex, _, _, info = N.train_tabular('ftt' if name == 'FT-Transformer' else 'moe', cfg, space, X[tr], y[tr],
                                                             X[va], y[va], {'test': X[te]}, seed=sd)
                    pt = ex['test']
                elif name == 'TF-IDF logistic regression':
                    from scipy import sparse
                    from sklearn.feature_extraction.text import TfidfVectorizer
                    T = np.array(texts, dtype=object)
                    vec = TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_df=0.9, sublinear_tf=True, max_features=50000,
                                          token_pattern=r'(?u)\b\w\w+\b|\[MASK\]').fit(T[tr])
                    pv, pt, info = fit_classic(name, cfg, sd, sparse.hstack([vec.transform(T), sparse.csr_matrix(A)]).tocsr(), y, tr, va, te)
                else:
                    pv, pt, info = fit_classic(name, cfg, sd, space['X'], y, tr, va, te)
                PV.append(pv), PT.append(pt), INFO.append(info)
            stem = os.path.join(out, '%s__%s' % (task['name'], name.replace(' ', '_').replace('(', '').replace(')', '')))
            np.savez_compressed(stem + '.npz', yv=y[va], pv=np.mean(PV, 0), PV=np.array(PV), yte=y[te], pt=np.mean(PT, 0), PT=np.array(PT))
            json.dump({'family': name, 'selected': cfg, 'val_AP_ensemble': L.ap(y[va], np.mean(PV, 0)), 'seed_info': INFO},
                      open(stem + '.json', 'w'), indent=1, default=str)
            print(name, 'calibration average precision %.4f' % L.ap(y[va], np.mean(PV, 0)), flush=True)


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2:])
