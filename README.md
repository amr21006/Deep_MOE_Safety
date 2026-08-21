# Deep Mixture of Experts (Deep MoE) for Construction Safety Informatics

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch 2.0+](https://img.shields.io/badge/PyTorch-2.0+-ee4c2c.svg)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](https://opensource.org/licenses/MIT)
Official PyTorch implementation and open reproducibility repository for the research article:
> **"A Deep Mixture of Experts Framework for Disentangling Rare and Severe Injury Signals in Construction Safety Unstructured Data"**  
> Working Paper / Preprint.

---

## 📌 Abstract & Overview

Accurate prospective identification of rare, life-altering occupational injuries (e.g., traumatic amputations) in construction remains a formidable challenge due to severe class imbalance (14.06% natural operational prevalence) and complex multimodal interactions between structured environmental indicators and unstructured supervisor narratives.

This repository provides the complete, self-contained PyTorch framework for **Deep Mixture of Experts (Deep MoE)**, combining:
1. **Multi-Head Feature Self-Attention ($d_k=48$, 4 heads)**: Captures dense non-linear interactions across multimodal tabular and lexical/neural embeddings.
2. **Temperature-Scaled Soft Gating Router ($\tau = 0.7$)**: Directs task precursor representations to specialized sub-networks without sparse gradient starvation.
3. **8 SwiGLU / SiLU Expert Sub-Networks**: Non-linear modular expert modules equipped with LayerNorm for stable long-tailed feature modeling.
4. **Class-Weighted Focal Loss ($\gamma = 2.0, \alpha = 0.85$)**: Dynamically down-weights easy non-amputation examples to prioritize rare severe injury mechanics.
5. **3-Regime Information Masking & Zero-Leakage Protocol**: Rigorously eliminates post-incident outcome descriptions (`[MASK]` regex) and clinical diagnosis codes (`Nature`, `Body Part`) to validate genuine pre-task hazard screening ($94.76\%$ recall, $91.01\% F_1$).

---

## 📁 Repository Structure

```
DeepMoE-Construction-Safety/
│
├── main.py                                  # Unified CLI Entrypoint (run training, benchmark, audit)
├── requirements.txt                          # Exact Python package dependencies
├── LICENSE                                   # MIT Open Source License
├── .gitignore                                # Standard Python/PyTorch/Jupyter ignore rules
├── README.md                                 # Comprehensive documentation and reproduction guide
│
├── data/                                     # Cohort datasets and pre-computed embeddings
│   ├── construction_osha_dataset.csv         # Raw OSHA Severe Injury Report cohort (N = 17,663 records)
│   └── minilm_embeddings_cache.npz           # Contextual neural embeddings (all-MiniLM-L6-v2, D = 396)
│
├── notebooks/                                # Interactive exploratory analytics and visualization
│   ├── CONSTRUCTION_SAFETY_PREDICTION.ipynb  # Interactive ML analytics & classification workflow
│   └── OSHA_Data_to_Hazard_Graph.ipynb       # Graph network analysis & hazard connectivity
│
├── src/                                      # Source code and modular machine learning pipelines
│   ├── __init__.py                           # Module initializer
│   ├── paths.py                              # Robust path & directory resolution utility
│   ├── DeepMoE_OSHA_Safety.py                # Master Deep MoE v1 pipeline (Training, Benchmarking, McNemar)
│   ├── deepmoe_v2.py                         # Deep MoE v2 (Token Self-Attention, Load-Balancing Router, Ensemble)
│   ├── rerun_leakage_audit.py                # Zero-leakage data processing & 3-regime information masking
│   ├── run_all_minilm_sota.py                # SOTA comparison suite on contextual neural embeddings (12 models)
│   ├── test_adversarial_leakage.py           # Automated adversarial zero-leakage test suite (5 audit gates)
│   ├── contextual_embedding_baseline.py      # Contextual embedding pipeline & baselines
│   ├── fair_representation_comparison.py     # Comparative representation evaluation
│   ├── rerun_clean_sensitivity.py            # Component-wise ablations & sensitivity sweeps
│   ├── validation_selected_sweep.py          # Validation-selected hyperparameter and capacity sweeps
│   ├── complete_wide_analysis.py             # End-to-end wide feature space pipeline
│   ├── final_wide_evidence.py                # Case-level evidence & error analysis
│   ├── confirm_v1_best.py                    # Baseline confirmation suite
│   ├── wide_prevalence.py                    # Prevalence adjustment & Bayesian operational utility analysis
│   ├── osha_weather.py                       # NOAA environmental weather feature enrichment utility
│   ├── gemini_embedding_experiment.py        # Experimental multimodal embedding pipeline
│   ├── compute_contextual_mcnemar.py         # Paired McNemar significance testing utility
│   └── export_all_results.py                 # Results aggregator
│
└── results/                                  # Verified JSON benchmark manifests
    ├── verified_evaluation_results.json      # Primary benchmark metrics & McNemar tests
    ├── verified_v2_results.json              # Deep MoE v2 multi-seed evaluation manifest
    ├── verified_contextual_embedding_results.json # Neural contextual embedding benchmark manifest
    ├── verified_leakage_controlled_results.json # Leakage-controlled benchmark manifest
    ├── verified_clean_sensitivity_results.json  # Clean-space sensitivity & temporal CV manifest
    ├── verified_ablations_results.json       # Component-wise ablation results manifest
    ├── verified_advanced_ablations_results.json # Hyperparameter sweeps (K, tau, gamma, alpha)
    ├── verified_feature_leakage_audit.json   # Information regimes masking manifest
    ├── verified_wide_complete_results.json   # Complete wide representation benchmark manifest
    ├── verified_random_split_results.json    # Random split comparison manifest
    └── leakage_audit_certificate.json        # Cryptographic zero-leakage compliance certificate
```

---

## 🚀 Quickstart & Installation

### 1. Clone Repository & Setup Environment

```bash
# Clone the repository
git clone https://github.com/amrmohy/DeepMoE-Construction-Safety.git
cd DeepMoE-Construction-Safety

# Create Python virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install exact dependencies
pip install -r requirements.txt
```

---

## ⚡ Execution & Reproduction Guide

You can run any benchmark directly via the unified CLI entrypoint `main.py` or by invoking the scripts in `src/`.

### 1. Automated Zero-Leakage Audit (5 Verification Gates)
Guarantees 100% compliance with temporal splitting, clinical code exclusion, outcome masking, and validation-only thresholding:
```bash
python main.py --mode leakage_audit
# Or directly:
python src/test_adversarial_leakage.py
```

### 2. Run Deep MoE v2 (Token Self-Attention & 5-Seed Ensemble)
Trains and evaluates the proposed Deep MoE model on the prospective test partition:
```bash
python main.py --mode moe_v2
# Or directly:
python src/deepmoe_v2.py
```

### 3. Run Full Neural SOTA Benchmark (12 Algorithms)
Evaluates 12 machine learning and deep learning algorithms under identical pre-task conditions:
```bash
python main.py --mode sota_minilm
# Or directly:
python src/run_all_minilm_sota.py
```

### 4. Run Master Deep MoE Benchmark Suite (v1 Baseline & McNemar Tests)
```bash
python main.py --mode moe_v1
# Or directly:
python src/DeepMoE_OSHA_Safety.py
```

### 5. Run Component Ablations & Sensitivity Sweeps
```bash
python main.py --mode sensitivity
# Or directly:
python src/rerun_clean_sensitivity.py
```

---

## 📜 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.
