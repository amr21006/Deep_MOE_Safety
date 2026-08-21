from __future__ import annotations
"""
Gemini Embeddings Experiment for Construction Safety Severe Injury Prediction.

Uses Google's models/gemini-embedding-2 model with task instruction:
  "task: classification | query: {masked_narrative}"

Features:
1. Applies strict 12-token regex masking to prevent lexical outcome leakage.
2. Formats narratives with the task-type classification prefix.
3. Batches API calls to Google GenAI with exponential backoff and rate-limiting.
4. Checkpoints partial embeddings to disk so it resumes seamlessly if interrupted.
5. Fuses 12 admissible tabular features with the Gemini embeddings (MRL 256-D).
6. Evaluates Logistic Regression, SVM (RBF), and compares with the wide TF-IDF benchmark.
7. Outputs: Codes/verified_gemini_embedding_results.json
"""

import json
import os
import sys
import time
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from statsmodels.stats.contingency_tables import mcnemar

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import deepmoe_v2 as V
import rerun_leakage_audit as R

MODEL_ID = "models/gemini-embedding-001"
OUT_JSON = os.path.join(HERE, "verified_gemini_embedding_results.json")
CACHE_FILE = os.path.join(HERE, "gemini_embeddings_cache.npz")
CHECKPOINT_DIR = os.path.join(HERE, "gemini_checkpoints")
BATCH_SIZE = 25
OUTPUT_DIM = 256  # MRL dimension (256-D)

DEFAULT_API_KEY = "AIzaSyBHZMd-h78cFJg5FnY2YhLq8n7nvVja0ZY"


def get_api_key() -> str:
    return os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY") or DEFAULT_API_KEY


def fetch_embeddings_batch_with_retry(texts: list[str], client, model_id: str = MODEL_ID, output_dim: int = OUTPUT_DIM, max_retries: int = 8):
    from google.genai import types
    
    formatted = [f"task: classification | query: {t}" for t in texts]
    
    for attempt in range(max_retries):
        try:
            response = client.models.embed_content(
                model=model_id,
                contents=formatted,
                config=types.EmbedContentConfig(
                    output_dimensionality=output_dim,
                ),
            )
            embeddings = [e.values for e in response.embeddings]
            return np.array(embeddings, dtype=np.float32)
        except Exception as e:
            err_str = str(e)
            if "429" in err_str or "RESOURCE_EXHAUSTED" in err_str:
                wait_time = min(60, 5 * (2 ** attempt))
                print(f"  [Rate Limit 429] Waiting {wait_time}s before retry (attempt {attempt+1}/{max_retries})...", flush=True)
                time.sleep(wait_time)
            else:
                print(f"  [API Error] {e}. Retrying in 10s...", flush=True)
                time.sleep(10)
                
    raise RuntimeError("Max retries exceeded for Gemini API call.")


def get_all_embeddings(frames: list, key: str = None) -> list[np.ndarray]:
    if os.path.exists(CACHE_FILE):
        print(f"Loading cached Gemini embeddings from {CACHE_FILE}...", flush=True)
        cached = np.load(CACHE_FILE)
        return [cached["train"], cached["val"], cached["test"]]
        
    os.makedirs(CHECKPOINT_DIR, exist_ok=True)
    api_key = key or get_api_key()
    from google import genai
    client = genai.Client(api_key=api_key)
    
    results = []
    names = ["train", "validation", "test"]
    for name, df in zip(names, frames):
        ckpt_path = os.path.join(CHECKPOINT_DIR, f"{name}_emb.npy")
        if os.path.exists(ckpt_path):
            print(f"Loading existing checkpoint for {name} from {ckpt_path}...", flush=True)
            emb = np.load(ckpt_path)
            results.append(emb)
            continue
            
        masked_texts = R.mask_text(df["Final Narrative"]).fillna("").astype(str).tolist()
        n = len(masked_texts)
        print(f"\nExtracting Gemini embeddings for {name} partition ({n} records)...", flush=True)
        
        all_emb = []
        for i in range(0, n, BATCH_SIZE):
            batch = masked_texts[i : i + BATCH_SIZE]
            emb = fetch_embeddings_batch_with_retry(batch, client, MODEL_ID, OUTPUT_DIM)
            all_emb.append(emb)
            print(f"  Processed {min(i + BATCH_SIZE, n)}/{n} records", flush=True)
            time.sleep(1.0)  # Steady pace to stay well within 60-100 RPM quota
            
        stacked = np.vstack(all_emb)
        np.save(ckpt_path, stacked)
        print(f"Saved {name} checkpoint to {ckpt_path}", flush=True)
        results.append(stacked)
        
    # Save combined cache
    np.savez_compressed(CACHE_FILE, train=results[0], val=results[1], test=results[2])
    print(f"Saved complete embeddings cache to {CACHE_FILE}", flush=True)
    return results


def main():
    print("="*70)
    print(f"Gemini Embeddings ({MODEL_ID}) Evaluation Pipeline")
    print(f"Task type: CLASSIFICATION | Output Dim: {OUTPUT_DIM}")
    print("="*70)
    
    frames = [R.train_df, R.val_df, R.test_df]
    emb_tr, emb_v, emb_te = get_all_embeddings(frames)
    
    # 12 admissible structured features
    base = R.ANTECEDENT_NUM + R.TEMPORAL
    scaler = StandardScaler()
    tab_tr = scaler.fit_transform(R.train_df[base].to_numpy(dtype=float))
    tab_v = scaler.transform(R.val_df[base].to_numpy(dtype=float))
    tab_te = scaler.transform(R.test_df[base].to_numpy(dtype=float))
    
    xtr = np.hstack([tab_tr, emb_tr])
    xv = np.hstack([tab_v, emb_v])
    xte = np.hstack([tab_te, emb_te])
    
    ytr, yv, yte = R.y_tr, R.y_v, R.y_te
    print(f"\nFused Multimodal Dimension: D = {xtr.shape[1]} (Tabular {tab_tr.shape[1]} + Gemini {emb_tr.shape[1]})", flush=True)
    
    classifiers = {
        "Gemini Logistic Regression": LogisticRegression(max_iter=3000, random_state=42),
        "Gemini SVM (RBF)": SVC(kernel="rbf", probability=True, random_state=42),
    }
    
    results = {}
    for name, clf in classifiers.items():
        print(f"\nTraining {name}...", flush=True)
        clf.fit(xtr, ytr)
        pv = clf.predict_proba(xv)[:, 1]
        pt = clf.predict_proba(xte)[:, 1]
        threshold, validation_f1 = V.best_f1_thr(pv, yv)
        score, pred = V.score(yte, pt, threshold)
        results[name] = {
            "validation_F1": validation_f1,
            "threshold": threshold,
            "test": score,
        }
        print(
            f"  [TEST] F1={score['F1']:.4f} | Recall={score['Recall']:.4f} | "
            f"Precision={score['Precision']:.4f} | ROC-AUC={score['ROC_AUC']:.4f} | PR-AUC={score['PR_AUC']:.4f}",
            flush=True
        )
        
    primary = json.load(open(os.path.join(HERE, "verified_v2_results.json"), encoding="utf-8"))
    report = {
        "protocol": (
            f"Google Gemini Embeddings ({MODEL_ID}) with task: classification prefix over "
            "12-root outcome-masked narratives + 12 admissible tabular features. "
            "Temporal split (train <=2022, val 2023, test 2024-2025). Thresholds chosen by validation F1."
        ),
        "model_id": MODEL_ID,
        "embedding_dim": OUTPUT_DIM,
        "feature_dim": int(xtr.shape[1]),
        "results": results,
        "wide_tfidf_comparators": {
            "Logistic Regression": primary["baselines"]["Logistic Regression"],
            "SVM (RBF)": primary["baselines"]["SVM (RBF)"],
            "Deep MoE (v2)": primary["v2_test"],
        }
    }
    
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(f"\n[SUCCESS] Wrote results to {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
