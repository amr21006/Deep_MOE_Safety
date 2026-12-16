"""
Wider masks, sensitivity on the 2023 validation year (development data only): Deep MoE (three seeds, settings
mask_extended_2023 and mask_breaks_2023, identical except for the mask) and the TF-IDF baseline
(mask_sensitivity_tfidf.py, to be run first). Writes outputs/mask_sensitivity.json.
Usage: python analysis/mask_sensitivity.py
"""
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
OUTD = os.path.join(ROOT, 'outputs')
JOB = os.path.join(ROOT, 'scores', 'mask_extended_2023')


def main():
    a = json.load(open(os.path.join(JOB, 'run__mask_strict__val2023.json')))
    b = json.load(open(os.path.join(JOB, 'run__mask_extended__val2023.json')))
    assert a['cfg'].get('text') == 'strict' and b['cfg'].get('text') == 'strict_ext'
    assert {k: v for k, v in a['cfg'].items() if k != 'text'} == {k: v for k, v in b['cfg'].items() if k != 'text'}
    t = json.load(open(os.path.join(OUTD, 'mask_sensitivity_tfidf.json')))
    out = {'deep_moe_strict': a['val_AP'], 'deep_moe_strict_ext': b['val_AP'], 'deep_moe_diff': b['val_AP'] - a['val_AP'],
           'deep_moe_seeds': len(a.get('seed_info', [])),
           'tfidf_strict': t['strict']['val2023_AP'], 'tfidf_strict_ext': t['strict_ext']['val2023_AP'],
           'tfidf_diff': t['difference_ext_minus_strict'],
           'tokens_strict': t['strict']['mask_tokens_per_narrative'], 'tokens_ext': t['strict_ext']['mask_tokens_per_narrative'],
           'fold': 'train 2015-2022, validate 2023 (epoch selected on 2023, as for every run)'}
    fxdir = os.path.join(ROOT, 'scores', 'mask_breaks_2023')
    out['fx_share_other'] = t['fx_words_share_development']['other']
    out['fx_share_amputation'] = t['fx_words_share_development']['amputation']
    for name, key in (('mask_breaks', 'fx'), ('mask_both', 'all')):
        f = os.path.join(fxdir, 'run__%s__val2023.json' % name)
        if os.path.exists(f):
            c = json.load(open(f))
            assert {k: v for k, v in c['cfg'].items() if k != 'text'} == {k: v for k, v in a['cfg'].items() if k != 'text'}
            out['deep_moe_strict_%s' % key] = c['val_AP']
            out['deep_moe_diff_%s' % key] = c['val_AP'] - a['val_AP']
            out['tfidf_strict_%s' % key] = t['strict_%s' % key]['val2023_AP']
            out['tfidf_diff_%s' % key] = t['strict_%s' % key]['val2023_AP'] - t['strict']['val2023_AP']
            out['tokens_%s' % key] = t['strict_%s' % key]['mask_tokens_per_narrative']
    json.dump(out, open(os.path.join(OUTD, 'mask_sensitivity.json'), 'w'), indent=1)
    print(json.dumps(out, indent=1))


if __name__ == '__main__':
    main()
