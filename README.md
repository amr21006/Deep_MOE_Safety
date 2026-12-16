# Identifying amputations in construction severe injury reports

Code, data and result files for classifying traumatic amputations in construction severe injury reports. The inputs of
the classifiers are first screened for admissibility; a deep mixture-of-experts classifier (Deep MoE) is then compared
with a fine-tuned transformer and fourteen other learners on reports from a later period.

## Data

Both files derive from the public OSHA Severe Injury Reports (https://www.osha.gov/severeinjury), construction sector
(NAICS 23).

- `data/cohort_2015_feb2025.csv.gz`: January 2015 to February 2025 (training and calibration)
- `data/test_mar_dec2025.csv`: March to December 2025 (test)

## Models

- `models/cohort.py`: loading, calendar partitions, narrative masks, attributes and the classical learners
- `models/deep_moe.py`: Deep MoE, its single-expert control and the pooled heads
- `models/neural_benchmarks.py`: FT-Transformer, fine-tuned MPNet and the mixture of experts on sentence embeddings
- `models/train_deep_moe.py`, `models/train_benchmarks.py`: training and scoring from a file of `models/settings/`

```
python models/train_deep_moe.py models/settings/deep_moe.json
python models/train_benchmarks.py models/settings/benchmarks.json "TF-IDF logistic regression"
```

## Scores and analysis

`scores/` holds the stored scores of every network on the calibration and test partitions, so the analysis runs without
training. Each script of `analysis/` writes one file of `outputs/`.

```
python analysis/compare_models.py     # test comparison, paired intervals, matched recall, operating points
python analysis/ablations.py          # narrative regimes
python analysis/screen_attributes.py  # lookup screen of coded fields, decision trees
python analysis/screen_words.py       # lookup screen of narrative words and word pairs
python analysis/coverage.py           # high-purity coverage of the attributes
python analysis/purity_cutoffs.py     # sensitivity of the screen to the purity cut-off
python analysis/routing.py            # gate weights and associations
python analysis/calibration.py        # calibration of the probabilities
python analysis/all_seeds.py          # comparison without the convergence rule
python analysis/mask_sensitivity_tfidf.py && python analysis/mask_sensitivity.py   # wider masks
python analysis/mask_root.py          # effect of one broad mask root
python analysis/empty_narratives.py   # narratives left empty by the cut before the outcome sentence
python analysis/code_changes.py       # codes absent from the earlier years
python analysis/partitions.py         # division shares, placeholder shares and narrative length
```

Install with `pip install -r requirements.txt` (Python 3.10 or later).
