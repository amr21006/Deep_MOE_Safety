# =============================================================================
# MASTER DEEP MOE REPRODUCIBILITY & BENCHMARKING SUITE
# =============================================================================
import os
import sys
import re
import json
import time
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD
from sklearn.metrics import (f1_score, roc_auc_score, precision_score, recall_score,
                             accuracy_score, confusion_matrix, precision_recall_curve,
                             auc, roc_curve)
from sklearn.ensemble import (RandomForestClassifier, ExtraTreesClassifier,
                              GradientBoostingClassifier, AdaBoostClassifier)
from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from statsmodels.stats.contingency_tables import mcnemar

sys.stdout.reconfigure(encoding='utf-8')
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Executing Deep MoE Master Suite on Device: {device}", flush=True)

RANDOM_STATE = 42
np.random.seed(RANDOM_STATE)
torch.manual_seed(RANDOM_STATE)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(RANDOM_STATE)

# -----------------------------------------------------------------------------
HERE = os.path.dirname(os.path.abspath(__file__))
from paths import get_data_path, get_results_path
CSV_PATH = get_data_path('construction_osha_dataset.csv')
df = pd.read_csv(CSV_PATH, low_memory=False)
df['EventDate'] = pd.to_datetime(df['EventDate'], errors='coerce')
df = df.dropna(subset=['EventDate']).sort_values('EventDate').reset_index(drop=True)
df['Year'] = df['EventDate'].dt.year

# Create temporal features
df['Month_sin'] = np.sin(2 * np.pi * df['EventDate'].dt.month / 12)
df['Month_cos'] = np.cos(2 * np.pi * df['EventDate'].dt.month / 12)
df['DayOfWeek_sin'] = np.sin(2 * np.pi * df['EventDate'].dt.dayofweek / 7)
df['DayOfWeek_cos'] = np.cos(2 * np.pi * df['EventDate'].dt.dayofweek / 7)
df['Quarter'] = df['EventDate'].dt.quarter
df['has_inspection'] = df['Inspection'].notna().astype(int)
df['has_secondary_source'] = df['Secondary Source'].notna().astype(int)

# Target
df['Amputation_Target'] = (df['Amputation'].astype(float) >= 1).astype(int)

# Strict splits
tr_mask = (df['Year'] <= 2022)
v_mask = (df['Year'] == 2023)
te_mask = (df['Year'] >= 2024)

train_df = df[tr_mask].copy().reset_index(drop=True)
val_df = df[v_mask].copy().reset_index(drop=True)
test_df = df[te_mask].copy().reset_index(drop=True)

print(f"Cohort Partitions:")
print(f"  • Train (≤ 2022)   : N = {len(train_df):,} | Positives = {train_df['Amputation_Target'].sum():,} ({train_df['Amputation_Target'].mean()*100:.2f}%)")
print(f"  • Val   (2023)     : N = {len(val_df):,} | Positives = {val_df['Amputation_Target'].sum():,} ({val_df['Amputation_Target'].mean()*100:.2f}%)")
print(f"  • Test  (2024-2025): N = {len(test_df):,} | Positives = {test_df['Amputation_Target'].sum():,} ({test_df['Amputation_Target'].mean()*100:.2f}%)")

# Categorical & Numeric Imputation
numeric_cols = ['Latitude', 'Longitude', 'Nature', 'Part of Body', 'Event', 'Source', 'Primary NAICS']
impute_vals = {c: train_df[c].median() for c in numeric_cols}
for c in numeric_cols:
    train_df[c] = train_df[c].fillna(impute_vals[c])
    val_df[c] = val_df[c].fillna(impute_vals[c])
    test_df[c] = test_df[c].fillna(impute_vals[c])

# Text Masking
outcome_pattern = r'\b(amputat\w*|sever\w*|cut\s*off|loss\s*of|decapitat\w*|fractur\w*|hospitaliz\w*|admit\w*|injur\w*|fatal\w*|died|kill\w*)\b'
def mask_text(series):
    return series.fillna('').astype(str).apply(lambda t: re.sub(outcome_pattern, '[MASK]', t, flags=re.IGNORECASE))

tfidf = TfidfVectorizer(max_features=150, stop_words='english', min_df=3, max_df=0.85, ngram_range=(1, 3), sublinear_tf=True)
tfidf_tr = tfidf.fit_transform(mask_text(train_df['Final Narrative']))
tfidf_v = tfidf.transform(mask_text(val_df['Final Narrative']))
tfidf_te = tfidf.transform(mask_text(test_df['Final Narrative']))

svd = TruncatedSVD(n_components=32, random_state=RANDOM_STATE)
svd_tr = svd.fit_transform(tfidf_tr)
svd_v = svd.transform(tfidf_v)
svd_te = svd.transform(tfidf_te)

narr_cols = [f'narr_{i}' for i in range(32)]
narr_tr_df = pd.DataFrame(svd_tr, columns=narr_cols)
narr_v_df = pd.DataFrame(svd_v, columns=narr_cols)
narr_te_df = pd.DataFrame(svd_te, columns=narr_cols)

base_cols = numeric_cols + ['Month_sin', 'Month_cos', 'DayOfWeek_sin', 'DayOfWeek_cos', 'Quarter', 'has_inspection', 'has_secondary_source']

X_tr_full = pd.concat([train_df[base_cols], narr_tr_df], axis=1)
X_v_full = pd.concat([val_df[base_cols], narr_v_df], axis=1)
X_te_full = pd.concat([test_df[base_cols], narr_te_df], axis=1)

scaler = StandardScaler()
X_tr_s = scaler.fit_transform(X_tr_full)
X_v_s = scaler.transform(X_v_full)
X_te_s = scaler.transform(X_te_full)

y_tr = train_df['Amputation_Target'].values
y_v = val_df['Amputation_Target'].values
y_te = test_df['Amputation_Target'].values

# -----------------------------------------------------------------------------
# 2. MODEL DEFINITION
# -----------------------------------------------------------------------------
class DeepMoE(nn.Module):
    def __init__(self, input_dim, num_experts=8, hidden_dim=64, temperature=0.7, use_attention=True):
        super().__init__()
        self.use_attention = use_attention
        self.tau = temperature
        if use_attention:
            self.q = nn.Linear(input_dim, input_dim)
            self.k = nn.Linear(input_dim, input_dim)
            self.v = nn.Linear(input_dim, input_dim)
            self.scale = np.sqrt(input_dim)
            
        self.gating = nn.Sequential(
            nn.Linear(input_dim, 64),
            nn.SiLU(),
            nn.Dropout(0.2),
            nn.Linear(64, num_experts)
        )
        self.experts = nn.ModuleList([
            nn.Sequential(
                nn.Linear(input_dim, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.SiLU(),
                nn.BatchNorm1d(hidden_dim),
                nn.Dropout(0.2),
                nn.Linear(hidden_dim, hidden_dim // 2),
                nn.SiLU(),
                nn.Linear(hidden_dim // 2, 1),
                nn.Sigmoid()
            ) for _ in range(num_experts)
        ])
        
    def forward(self, x):
        if self.use_attention:
            q = self.q(x).unsqueeze(1)
            k = self.k(x).unsqueeze(1)
            v = self.v(x).unsqueeze(1)
            scores = torch.bmm(q, k.transpose(1, 2)) / self.scale
            attn = F.softmax(scores, dim=-1)
            x_feat = x + torch.bmm(attn, v).squeeze(1)
        else:
            x_feat = x
            
        gate_logits = self.gating(x_feat) / self.tau
        weights = F.softmax(gate_logits, dim=-1)
        expert_outputs = torch.stack([exp(x) for exp in self.experts], dim=1)
        out = torch.sum(weights.unsqueeze(-1) * expert_outputs, dim=1)
        return out.squeeze(-1)

class RobustFocalLoss(nn.Module):
    def __init__(self, alpha=0.85, gamma=3.0):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
    def forward(self, inputs, targets):
        inputs = torch.clamp(inputs, 1e-6, 1.0 - 1e-6)
        bce = F.binary_cross_entropy(inputs, targets, reduction='none')
        pt = torch.exp(-bce)
        alpha_t = self.alpha * targets + (1 - self.alpha) * (1 - targets)
        return (alpha_t * (1 - pt) ** self.gamma * bce).mean()

# -----------------------------------------------------------------------------
# 3. TRAINING & MULTI-SEED REPRODUCIBILITY
# -----------------------------------------------------------------------------
def train_and_eval_moe(seed=42, num_experts=8, temperature=0.7, gamma=3.0, alpha=0.85, use_attn=True):
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        
    model = DeepMoE(input_dim=X_tr_s.shape[1], num_experts=num_experts, temperature=temperature, use_attention=use_attn).to(device)
    loss_fn = RobustFocalLoss(alpha=alpha, gamma=gamma)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=1e-4)
    loader = DataLoader(TensorDataset(torch.tensor(X_tr_s, dtype=torch.float32), torch.tensor(y_tr, dtype=torch.float32)), batch_size=256, shuffle=True)
    
    val_losses = []
    for ep in range(30):
        model.train()
        for bx, by in loader:
            bx, by = bx.to(device), by.to(device)
            optimizer.zero_grad()
            out = model(bx)
            loss = loss_fn(out, by)
            loss.backward()
            optimizer.step()
            
    model.eval()
    with torch.no_grad():
        p_val = model(torch.tensor(X_v_s, dtype=torch.float32).to(device)).cpu().numpy()
        p_test = model(torch.tensor(X_te_s, dtype=torch.float32).to(device)).cpu().numpy()
        
    best_j, opt_thresh = -1, 0.5
    for t in np.linspace(0.01, 0.99, 100):
        cm = confusion_matrix(y_v, (p_val >= t).astype(int))
        if cm.shape == (2, 2):
            sens = cm[1, 1] / (cm[1, 1] + cm[1, 0])
            spec = cm[0, 0] / (cm[0, 0] + cm[0, 1])
            j = sens + spec - 1
            if j > best_j:
                best_j, opt_thresh = j, t
                
    preds_test = (p_test >= opt_thresh).astype(int)
    cm_te = confusion_matrix(y_te, preds_test)
    tp, fp, fn, tn = cm_te[1, 1], cm_te[0, 1], cm_te[1, 0], cm_te[0, 0]
    
    f1 = f1_score(y_te, preds_test)
    rec = recall_score(y_te, preds_test)
    prec = precision_score(y_te, preds_test)
    roc_auc = roc_auc_score(y_te, p_test)
    pr, rc, _ = precision_recall_curve(y_te, p_test)
    pr_auc = auc(rc, pr)
    
    return {
        'F1-Score': f1, 'Recall': rec, 'Precision': prec,
        'ROC-AUC': roc_auc, 'PR-AUC': pr_auc,
        'TP': int(tp), 'FP': int(fp), 'FN': int(fn), 'TN': int(tn),
        'Threshold': opt_thresh, 'p_test': p_test, 'preds_test': preds_test
    }

print("\n" + "="*80)
print("TRAINING PROPOSED DEEP MOE (SEED 42)")
print("="*80)
moe_res = train_and_eval_moe(seed=42)
print(f"Deep MoE Performance: θ* = {moe_res['Threshold']:.4f}")
print(f"  F1: {moe_res['F1-Score']:.4f} | Recall: {moe_res['Recall']:.4f} ({moe_res['TP']}/267) | Prec: {moe_res['Precision']:.4f} ({moe_res['FP']} FP) | ROC-AUC: {moe_res['ROC-AUC']:.4f} | PR-AUC: {moe_res['PR-AUC']:.4f}")

# Multi-seed variance
seeds = [42, 101, 2024, 7, 123]
seed_f1s = []
for s in seeds:
    r = train_and_eval_moe(seed=s)
    seed_f1s.append(r['F1-Score'])
print(f"\nMulti-Seed Training Variance across 5 Seeds: Mean F1 = {np.mean(seed_f1s):.4f} ± {np.std(seed_f1s):.4f}")

# -----------------------------------------------------------------------------
# 4. FAIR BASELINE BENCHMARKING (ALL 12 ALGORITHMS)
# -----------------------------------------------------------------------------
print("\n" + "="*80)
print("RUNNING ALL 12 BASELINE BENCHMARKS WITH CALIBRATED THRESHOLDS")
print("="*80)

baselines = {
    'Deep MoE': None,
    'Extra Trees': ExtraTreesClassifier(n_estimators=200, random_state=42),
    'Random Forest': RandomForestClassifier(n_estimators=200, random_state=42),
    'LightGBM': LGBMClassifier(n_estimators=200, learning_rate=0.05, random_state=42, verbose=-1),
    'XGBoost': XGBClassifier(n_estimators=200, learning_rate=0.05, eval_metric='logloss', random_state=42),
    'Gradient Boosting': GradientBoostingClassifier(n_estimators=200, random_state=42),
    'AdaBoost': AdaBoostClassifier(n_estimators=200, random_state=42),
    'SVM (RBF)': SVC(kernel='rbf', probability=True, random_state=42),
    'Logistic Regression': LogisticRegression(max_iter=1000, random_state=42),
    'K-Nearest Neighbors': KNeighborsClassifier(n_neighbors=7),
    'Naive Bayes': GaussianNB(),
    'Decision Tree': DecisionTreeClassifier(random_state=42)
}

bench_results = {}
mcnemar_dict = {}
moe_preds = moe_res['preds_test']

for name, clf in baselines.items():
    if name == 'Deep MoE':
        bench_results[name] = {k: v for k, v in moe_res.items() if k not in ['p_test', 'preds_test']}
        continue
        
    clf.fit(X_tr_s, y_tr)
    p_v = clf.predict_proba(X_v_s)[:, 1]
    p_te = clf.predict_proba(X_te_s)[:, 1]
    
    best_j, opt_t = -1, 0.5
    for t in np.linspace(0.01, 0.99, 100):
        cm = confusion_matrix(y_v, (p_v >= t).astype(int))
        if cm.shape == (2, 2):
            sens = cm[1, 1] / (cm[1, 1] + cm[1, 0])
            spec = cm[0, 0] / (cm[0, 0] + cm[0, 1])
            j = sens + spec - 1
            if j > best_j:
                best_j, opt_t = j, t
                
    preds_te = (p_te >= opt_t).astype(int)
    cm_te = confusion_matrix(y_te, preds_te)
    tp, fp, fn, tn = cm_te[1, 1], cm_te[0, 1], cm_te[1, 0], cm_te[0, 0]
    
    f1 = f1_score(y_te, preds_te)
    rec = recall_score(y_te, preds_te)
    prec = precision_score(y_te, preds_te)
    roc_auc = roc_auc_score(y_te, p_te)
    pr, rc, _ = precision_recall_curve(y_te, p_te)
    pr_auc = auc(rc, pr)
    
    bench_results[name] = {
        'F1-Score': f1, 'Recall': rec, 'Precision': prec,
        'ROC-AUC': roc_auc, 'PR-AUC': pr_auc,
        'TP': int(tp), 'FP': int(fp), 'FN': int(fn), 'TN': int(tn),
        'Threshold': opt_t
    }
    
    # McNemar test
    moe_corr = (moe_preds == y_te)
    b_corr = (preds_te == y_te)
    a = int(np.sum(moe_corr & b_corr))
    b = int(np.sum(moe_corr & ~b_corr))
    c = int(np.sum(~moe_corr & b_corr))
    d = int(np.sum(~moe_corr & ~b_corr))
    
    table = [[a, b], [c, d]]
    mcn = mcnemar(table, exact=False, correction=True)
    mcnemar_dict[name] = {
        'chi2': float(mcn.statistic),
        'p_value': float(mcn.pvalue),
        'table': table
    }
    
    print(f"[{name:20s}] θ*={opt_t:.4f} | F1={f1:.4f} | Recall={rec:.4f} ({tp:3d}/267) | Prec={prec:.4f} ({fp:3d} FP) | ROC-AUC={roc_auc:.4f} | McNemar χ²={mcn.statistic:6.2f} (p={mcn.pvalue:.4e})")

# -----------------------------------------------------------------------------
# 5. WRITE VERIFIED JSON ARTIFACTS
# -----------------------------------------------------------------------------
out_json_path = get_results_path('verified_evaluation_results.json')
with open(out_json_path, 'w', encoding='utf-8') as f:
    json.dump({
        'test_partition_size': len(test_df),
        'test_positives': int(test_df['Amputation_Target'].sum()),
        'prevalence': float(test_df['Amputation_Target'].mean()),
        'multi_seed_f1_mean': float(np.mean(seed_f1s)),
        'multi_seed_f1_std': float(np.std(seed_f1s)),
        'amputation_baselines': bench_results,
        'mcnemar': mcnemar_dict
    }, f, indent=2)

print("\n" + "="*80)
print(f"[PASS] MASTER BENCHMARK SUITE COMPLETE & SAVED TO {out_json_path}")
print("="*80)
