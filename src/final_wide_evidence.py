from __future__ import annotations
from paths import get_data_path, get_results_path
"""
Generate the remaining evidence required for the wide Deep MoE revision.

This script is deliberately separate from ``complete_wide_analysis.py`` so the
long-running information-regime job does not need to be repeated or modified.
It addresses three reviewer-facing gaps under the already selected v2 protocol:

1. compare the reported Deep MoE with a *parameter-matched* monolithic network;
2. record honest epoch-level training/validation curves for all five seeds;
3. retain test probabilities and a small, auditable error-case file for qualitative
   review (the manuscript will paraphrase cases rather than reproduce narratives).

All model and threshold choices are made from the 2023 validation partition.
The 2024--2025 test partition is scored only after the validation-AP best epoch
has been restored. Outcome-code fields remain excluded from every input.

Outputs
-------
Codes/verified_final_wide_evidence.json
Codes/verified_final_wide_predictions.csv
Codes/verified_final_wide_error_cases.csv
"""

import copy
import hashlib
import json
import os
import sys

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import average_precision_score, f1_score
from statsmodels.stats.contingency_tables import mcnemar
from torch.utils.data import DataLoader, TensorDataset

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import deepmoe_v2 as V
import rerun_leakage_audit as R

OUT_JSON = get_results_path("verified_final_wide_evidence.json")
OUT_PRED = get_data_path("verified_final_wide_predictions.csv")
OUT_CASES = get_data_path("verified_final_wide_error_cases.csv")
SEEDS = [42, 101, 2024, 7, 123]
EPOCHS = 45

BASE = json.load(open(get_results_path("verified_v2_results.json"), encoding="utf-8"))
CFG = BASE["selected_config"]
XTR, XV, XTE = V.Xtr, V.Xv, V.Xte
YTR, YV, YTE = R.y_tr, R.y_v, R.y_te
SPANS = V.SPANS
DEVICE = V.DEVICE


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class ParameterMatchedMLP(nn.Module):
    """One classifier with the same token encoder and nearly the MoE parameter count."""

    def __init__(self, spans, hidden: int, d_model=48, heads=4, dropout=0.15):
        super().__init__()
        self.spans = spans
        self.proj = nn.ModuleList([nn.Linear(b - a, d_model) for a, b in spans])
        self.tok_norm = nn.LayerNorm(d_model)
        self.pos = nn.Parameter(torch.zeros(1, len(spans), d_model))
        nn.init.normal_(self.pos, std=0.02)
        self.attn = nn.MultiheadAttention(
            d_model, heads, dropout=dropout, batch_first=True
        )
        self.attn_norm = nn.LayerNorm(d_model)
        self.ff = nn.Sequential(
            nn.Linear(d_model, d_model * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 2, d_model),
        )
        self.ff_norm = nn.LayerNorm(d_model)
        pooled = d_model * len(spans)
        self.classifier = nn.Sequential(
            nn.Linear(pooled, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, hidden // 2),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden // 2, 1),
        )

    def encode(self, x):
        toks = torch.stack(
            [p(x[:, a:b]) for p, (a, b) in zip(self.proj, self.spans)], dim=1
        )
        h = self.tok_norm(toks) + self.pos
        a, _ = self.attn(h, h, h, need_weights=False)
        h = self.attn_norm(h + a)
        h = self.ff_norm(h + self.ff(h))
        return h.flatten(1)

    def forward(self, x):
        return torch.sigmoid(self.classifier(self.encode(x)).squeeze(-1))


def count_parameters(model: nn.Module) -> int:
    return int(sum(p.numel() for p in model.parameters() if p.requires_grad))


def matched_hidden(target: int) -> tuple[int, int]:
    """Choose an even MLP width with total parameters closest to ``target``."""
    probe = ParameterMatchedMLP(
        SPANS,
        hidden=2,
        d_model=CFG["d_model"],
        heads=CFG["heads"],
        dropout=CFG["dropout"],
    )
    classifier_probe = count_parameters(probe.classifier)
    encoder_parameters = count_parameters(probe) - classifier_probe
    pooled = CFG["d_model"] * len(SPANS)

    def total(h: int) -> int:
        h2 = h // 2
        classifier = (pooled * h + h) + 2 * h + (h * h2 + h2) + (h2 + 1)
        return encoder_parameters + classifier

    candidates = [(abs(total(h) - target), h, total(h)) for h in range(2, 2002, 2)]
    _, h, n = min(candidates)
    return h, n


def probabilities(model: nn.Module, x: torch.Tensor) -> torch.Tensor:
    out = model(x)
    return out[0] if isinstance(out, tuple) else out


def train_one(kind: str, seed: int, mlp_hidden: int):
    set_seed(seed)
    if kind == "deep_moe":
        V.USE_ATTENTION = True
        model = V.DeepMoEv2(
            SPANS,
            d_model=CFG["d_model"],
            heads=CFG["heads"],
            num_experts=CFG["K"],
            hidden=CFG["hidden"],
            temperature=CFG["tau"],
            dropout=CFG["dropout"],
        ).to(DEVICE)
    elif kind == "parameter_matched_mlp":
        model = ParameterMatchedMLP(
            SPANS,
            hidden=mlp_hidden,
            d_model=CFG["d_model"],
            heads=CFG["heads"],
            dropout=CFG["dropout"],
        ).to(DEVICE)
    else:
        raise ValueError(kind)

    opt = torch.optim.AdamW(model.parameters(), lr=CFG["lr"], weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS)
    loss_fn = V.FocalLoss(CFG["alpha"], CFG["gamma"])
    loader = DataLoader(
        TensorDataset(
            torch.tensor(XTR, dtype=torch.float32),
            torch.tensor(YTR, dtype=torch.float32),
        ),
        batch_size=256,
        shuffle=True,
        drop_last=True,
        pin_memory=(DEVICE.type == "cuda"),
    )
    tv = torch.tensor(XV, dtype=torch.float32).to(DEVICE)
    tt = torch.tensor(XTE, dtype=torch.float32).to(DEVICE)
    yv_t = torch.tensor(YV, dtype=torch.float32).to(DEVICE)

    best_ap = -1.0
    best_epoch = -1
    best_state = None
    history = []
    for epoch in range(1, EPOCHS + 1):
        model.train()
        running = 0.0
        seen = 0
        for bx, by in loader:
            bx, by = bx.to(DEVICE), by.to(DEVICE)
            opt.zero_grad()
            p = probabilities(model, bx)
            loss = loss_fn(p, by)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            running += float(loss.detach().cpu()) * len(by)
            seen += len(by)
        sched.step()

        model.eval()
        with torch.no_grad():
            pv_t = probabilities(model, tv)
            pv = pv_t.cpu().numpy()
            val_loss = float(loss_fn(pv_t, yv_t).cpu())
        val_ap = float(average_precision_score(YV, pv))
        threshold, val_f1 = V.best_f1_thr(pv, YV)
        history.append(
            {
                "epoch": epoch,
                "train_loss": running / max(seen, 1),
                "validation_loss": val_loss,
                "validation_AP": val_ap,
                "validation_F1": val_f1,
                "validation_F1_threshold": threshold,
                "learning_rate": float(opt.param_groups[0]["lr"]),
            }
        )
        if val_ap > best_ap:
            best_ap = val_ap
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())

    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        pv = probabilities(model, tv).cpu().numpy()
        pt = probabilities(model, tt).cpu().numpy()
    threshold, validation_f1 = V.best_f1_thr(pv, YV)
    test_score, _ = V.score(YTE, pt, threshold)
    return {
        "seed": seed,
        "best_epoch_by_validation_AP": best_epoch,
        "best_validation_AP": best_ap,
        "validation_F1_at_restored_epoch": validation_f1,
        "validation_threshold": threshold,
        "test": test_score,
        "history": history,
        "validation_probabilities": pv,
        "test_probabilities": pt,
    }


def jsonable_run(run):
    return {k: v for k, v in run.items() if not k.endswith("probabilities")}


def model_summary(runs):
    pv = np.mean([r["validation_probabilities"] for r in runs], axis=0)
    pt = np.mean([r["test_probabilities"] for r in runs], axis=0)
    threshold, validation_f1 = V.best_f1_thr(pv, YV)
    score, pred = V.score(YTE, pt, threshold)
    f1s = np.array([r["test"]["F1"] for r in runs], dtype=float)
    return {
        "per_seed": [jsonable_run(r) for r in runs],
        "F1_mean": float(f1s.mean()),
        "F1_sd": float(f1s.std(ddof=1)),
        "ensemble_validation_F1": validation_f1,
        "ensemble": score,
        "validation_probabilities": pv,
        "test_probabilities": pt,
        "test_predictions": pred,
    }


def case_id(row_number: int, narrative: str) -> str:
    raw = f"{row_number}|{narrative}".encode("utf-8", errors="replace")
    return hashlib.sha256(raw).hexdigest()[:12]


def main() -> None:
    full_probe = V.DeepMoEv2(
        SPANS,
        d_model=CFG["d_model"],
        heads=CFG["heads"],
        num_experts=CFG["K"],
        hidden=CFG["hidden"],
        temperature=CFG["tau"],
        dropout=CFG["dropout"],
    )
    full_params = count_parameters(full_probe)
    mlp_hidden, mlp_params = matched_hidden(full_params)
    print(
        "parameter match: Deep MoE=%s; monolithic MLP hidden=%d, params=%s (%+.3f%%)"
        % (
            format(full_params, ","),
            mlp_hidden,
            format(mlp_params, ","),
            100 * (mlp_params - full_params) / full_params,
        ),
        flush=True,
    )

    all_runs = {}
    for kind in ["deep_moe", "parameter_matched_mlp"]:
        print(f"\n=== {kind} ===", flush=True)
        runs = []
        for seed in SEEDS:
            run = train_one(kind, seed, mlp_hidden)
            runs.append(run)
            t = run["test"]
            print(
                "  seed %-4d best_epoch=%2d F1=%.4f R=%.4f P=%.4f"
                % (
                    seed,
                    run["best_epoch_by_validation_AP"],
                    t["F1"],
                    t["Recall"],
                    t["Precision"],
                ),
                flush=True,
            )
        all_runs[kind] = model_summary(runs)
        e = all_runs[kind]["ensemble"]
        print(
            "  ENSEMBLE F1=%.4f R=%.4f P=%.4f ROC=%.4f PR=%.4f"
            % (e["F1"], e["Recall"], e["Precision"], e["ROC_AUC"], e["PR_AUC"]),
            flush=True,
        )

    deep = all_runs["deep_moe"]
    mlp = all_runs["parameter_matched_mlp"]
    deep_correct = deep["test_predictions"] == YTE
    mlp_correct = mlp["test_predictions"] == YTE
    paired_table = [
        [int(np.sum(deep_correct & mlp_correct)), int(np.sum(deep_correct & ~mlp_correct))],
        [int(np.sum(~deep_correct & mlp_correct)), int(np.sum(~deep_correct & ~mlp_correct))],
    ]
    paired_test = mcnemar(paired_table, exact=False, correction=True)
    report = {
        "protocol": (
            "Wide leakage-controlled D=236 representation; configuration and best epoch "
            "selected using the 2023 validation partition; threshold selected by validation "
            "F1; five-seed probability ensemble; 2024-2025 test evaluated after restoration "
            "of the validation-AP best epoch. Nature and Part of Body excluded."
        ),
        "selected_config": CFG,
        "seeds": SEEDS,
        "epochs": EPOCHS,
        "parameter_match": {
            "deep_moe_parameters": full_params,
            "monolithic_hidden_width": mlp_hidden,
            "monolithic_parameters": mlp_params,
            "absolute_difference": mlp_params - full_params,
            "percent_difference": 100 * (mlp_params - full_params) / full_params,
        },
        "deep_moe": {k: v for k, v in deep.items() if k not in {
            "validation_probabilities", "test_probabilities", "test_predictions"
        }},
        "parameter_matched_mlp": {k: v for k, v in mlp.items() if k not in {
            "validation_probabilities", "test_probabilities", "test_predictions"
        }},
        "ensemble_F1_difference_deep_moe_minus_mlp": (
            deep["ensemble"]["F1"] - mlp["ensemble"]["F1"]
        ),
        "paired_mcnemar_deep_moe_vs_parameter_matched_mlp": {
            "table": paired_table,
            "chi2_continuity_corrected": float(paired_test.statistic),
            "p_value": float(paired_test.pvalue),
            "significant_at_0.05": bool(paired_test.pvalue < 0.05),
        },
        "reproduction_check_against_verified_v2": {
            "expected_F1": BASE["v2_test"]["F1"],
            "observed_F1": deep["ensemble"]["F1"],
            "absolute_difference": abs(deep["ensemble"]["F1"] - BASE["v2_test"]["F1"]),
        },
    }
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    test = R.test_df.reset_index(drop=True).copy()
    narratives = test["Final Narrative"].fillna("").astype(str)
    pred = pd.DataFrame(
        {
            "case_id": [case_id(i, text) for i, text in enumerate(narratives)],
            "test_row": np.arange(len(test)),
            "year": test["Year"].astype(int),
            "actual": YTE.astype(int),
            "deep_moe_probability": deep["test_probabilities"],
            "deep_moe_prediction": deep["test_predictions"].astype(int),
            "parameter_matched_mlp_probability": mlp["test_probabilities"],
            "parameter_matched_mlp_prediction": mlp["test_predictions"].astype(int),
        }
    )
    pred.to_csv(OUT_PRED, index=False)

    # Select high-confidence and decision-boundary errors for manual qualitative coding.
    errors = pred[pred["actual"] != pred["deep_moe_prediction"]].copy()
    errors["error_type"] = np.where(errors["actual"] == 1, "FN", "FP")
    errors["distance_from_threshold"] = (
        errors["deep_moe_probability"] - deep["ensemble"]["Threshold"]
    ).abs()
    selected = []
    for error_type in ["FN", "FP"]:
        group = errors[errors["error_type"] == error_type]
        high_conf = group.sort_values("distance_from_threshold", ascending=False).head(5)
        boundary = group.sort_values("distance_from_threshold", ascending=True).head(5)
        block = pd.concat([high_conf.assign(selection="high_confidence"),
                           boundary.assign(selection="near_threshold")])
        selected.append(block)
    cases = pd.concat(selected).drop_duplicates("case_id").copy()
    source = test.iloc[cases["test_row"].to_numpy()].reset_index(drop=True)
    cases = cases.reset_index(drop=True)
    for col in ["Event", "Source", "Primary NAICS", "Final Narrative"]:
        if col in source.columns:
            cases[col] = source[col].to_numpy()
    cases["masked_narrative"] = R.mask_text(cases["Final Narrative"]).to_numpy()
    cases.drop(columns=["Final Narrative"], inplace=True)
    cases.to_csv(OUT_CASES, index=False)

    print(f"\n[WROTE] {OUT_JSON}", flush=True)
    print(f"[WROTE] {OUT_PRED}", flush=True)
    print(f"[WROTE] {OUT_CASES}", flush=True)


if __name__ == "__main__":
    main()
