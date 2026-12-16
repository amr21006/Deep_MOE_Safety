"""
Test comparison with every seed kept, that is without the convergence rule of compare_models.drop_failed_runs: the
fine-tuned MPNet with one learning rate then averages all five seeds. The form with two learning rates, whose runs all
converge, is left out. Writes outputs/comparison_all_seeds.json. Usage: python analysis/all_seeds.py
"""
import json
import os
import tempfile

import compare_models as A

def main():
    target, A.OUT = os.path.join(A.OUT, 'comparison_all_seeds.json'), tempfile.mkdtemp()
    A.drop_failed_runs = lambda z, gap=None: (z, [])
    A.EXTRA_FORMS = {}
    A.analyze('confirm', 'Deep MoE', A.RUNS)
    out = json.load(open(os.path.join(A.OUT, 'comparison.json')))
    json.dump(out, open(target, 'w'), indent=1)
    v = out['models']['Fine-tuned MPNet']
    print(v['n_seeds'], v['PR_AUC'], v['vs_reference']['PR_AUC_ref_minus_model'], v['vs_reference']['mcnemar_p_BH'])


if __name__ == '__main__':
    main()
