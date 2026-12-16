"""
Neural benchmark learners.

EmbeddingMoE   mixture of experts on a frozen sentence embedding: contiguous groups of embedding dimensions and the
               attribute groups as tokens, one self-attention block, a dense softmax gate over K expert networks; K = 1
               is the single expert on sentence embeddings
FTTransformer  Gorishniy et al. (2021): one token per numerical feature, one token per categorical field, a [CLS] token,
               pre-norm transformer blocks and a head on [CLS]
FineTunedMPNet all-mpnet-base-v2 fine-tuned end to end on the masked narrative, with the attributes concatenated to the
               mean-pooled text representation
Epochs are selected on the average precision of the calibration partition only.
"""
import math
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import average_precision_score

DEV = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


def n_params(m):
    return int(sum(p.numel() for p in m.parameters()))


# ------------------------------------------------------------------ mixture of experts on sentence embeddings
class EmbeddingMoE(nn.Module):
    def __init__(self, spans, d_model=48, heads=4, K=8, hidden=96, tau=0.7, dropout=0.15):
        super().__init__()
        self.spans, self.tau, self.K = spans, tau, K
        self.proj = nn.ModuleList([nn.Linear(b - a, d_model) for a, b in spans])
        self.tok_norm = nn.LayerNorm(d_model)
        self.pos = nn.Parameter(torch.randn(1, len(spans), d_model) * 0.02)
        self.attn = nn.MultiheadAttention(d_model, heads, dropout=dropout, batch_first=True)
        self.attn_norm = nn.LayerNorm(d_model)
        self.ff = nn.Sequential(nn.Linear(d_model, 2 * d_model), nn.GELU(), nn.Dropout(dropout),
                                nn.Linear(2 * d_model, d_model))
        self.ff_norm = nn.LayerNorm(d_model)
        pooled = d_model * len(spans)
        if K > 1:
            self.gating = nn.Sequential(nn.Linear(pooled, 96), nn.SiLU(), nn.Dropout(dropout), nn.Linear(96, K))
        self.experts = nn.ModuleList([nn.Sequential(
            nn.Linear(pooled, hidden), nn.LayerNorm(hidden), nn.SiLU(), nn.Dropout(dropout),
            nn.Linear(hidden, hidden // 2), nn.SiLU(), nn.Dropout(dropout),
            nn.Linear(hidden // 2, 1)) for _ in range(K)])

    def forward(self, x):
        h = torch.stack([p(x[:, a:b]) for p, (a, b) in zip(self.proj, self.spans)], 1)
        h = self.tok_norm(h) + self.pos
        a, _ = self.attn(h, h, h, need_weights=False)
        h = self.attn_norm(h + a)
        h = self.ff_norm(h + self.ff(h))
        z = h.flatten(1)
        logits = torch.cat([e(z) for e in self.experts], -1)
        if self.K == 1:
            return logits.squeeze(-1), None
        gate = F.softmax(self.gating(z) / self.tau, -1)
        return (gate * logits).sum(-1), gate


# ------------------------------------------------------------------ FT-Transformer
class FTTransformer(nn.Module):
    def __init__(self, num_idx, cat_spans, d=64, layers=2, heads=4, dropout=0.1):
        super().__init__()
        self.register_buffer('num_idx', torch.tensor(num_idx, dtype=torch.long))
        self.cat_spans = cat_spans
        n = len(num_idx)
        s = 1 / math.sqrt(d)
        self.num_w = nn.Parameter(torch.empty(n, d).uniform_(-s, s))
        self.num_b = nn.Parameter(torch.empty(n, d).uniform_(-s, s))
        self.cat = nn.ModuleList([nn.Linear(b - a, d) for a, b in cat_spans])
        self.cls = nn.Parameter(torch.empty(1, 1, d).uniform_(-s, s))
        layer = nn.TransformerEncoderLayer(d, heads, dim_feedforward=int(d * 4 / 3) * 2, dropout=dropout,
                                           activation='gelu', batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.head = nn.Sequential(nn.LayerNorm(d), nn.ReLU(), nn.Linear(d, 1))

    def forward(self, x):
        xn = x[:, self.num_idx]
        tok = [xn.unsqueeze(-1) * self.num_w + self.num_b]
        if len(self.cat_spans):
            tok.append(torch.stack([c(x[:, a:b]) for c, (a, b) in zip(self.cat, self.cat_spans)], 1))
        h = torch.cat([self.cls.expand(x.shape[0], -1, -1)] + tok, 1)
        h = self.enc(h)
        return self.head(h[:, 0]).squeeze(-1), None


# ------------------------------------------------------------------ losses
def loss_fn(kind, logit, y, pos_weight):
    if kind == 'bce':
        return F.binary_cross_entropy_with_logits(logit, y)
    if kind == 'bce_pw':
        return F.binary_cross_entropy_with_logits(logit, y, pos_weight=pos_weight)
    alpha, gamma = kind[1], kind[2]
    bce = F.binary_cross_entropy_with_logits(logit, y, reduction='none')
    pt = torch.exp(-bce)
    at = alpha * y + (1 - alpha) * (1 - y)
    return (at * (1 - pt) ** gamma * bce).mean()


def load_balance(gate):
    P = gate.mean(0)
    f = F.one_hot(gate.argmax(-1), gate.shape[-1]).float().mean(0)
    return gate.shape[-1] * (f * P).sum()


def _scores(m, X, bs=2048, amp=False):
    out, gates = [], []
    with torch.no_grad():
        for s in range(0, X.shape[0], bs):
            with torch.autocast('cuda', dtype=torch.bfloat16, enabled=amp and DEV.type == 'cuda'):
                lg, g = m(X[s:s + bs])
            out.append(torch.sigmoid(lg.float()))
            if g is not None:
                gates.append(g.float())
    return torch.cat(out).cpu().numpy(), (torch.cat(gates).cpu().numpy() if gates else None)


def train_tabular(kind, cfg, space, Xtr, ytr, Xv, yv, extra=None, seed=42, epochs=None, bs=256):
    """kind: 'moe' (mixture or single expert on sentence embeddings) or 'ftt'. extra: dict name -> X scored at the
    selected epoch (test, second calibration half). Returns val scores, extra scores, test gate,
    best val AP, info."""
    import os
    epochs = epochs or (1 if os.environ.get('SMOKE') == '1' else 40)
    torch.manual_seed(seed)
    np.random.seed(seed)
    if kind == 'moe':
        m = EmbeddingMoE(space['spans'], cfg['d_model'], cfg['heads'], cfg['K'], cfg['hidden'],
                    cfg.get('tau', 1.0), cfg['dropout'])
        lr, wd = cfg['lr'], 1e-4
    else:
        A = space['n_attr_cols']
        nnum = space['n_numeric_attr']
        cat_spans, o = [], nnum
        for _, w in space['cat_groups']:
            cat_spans.append((o, o + w))
            o += w
        num_idx = list(range(nnum)) + list(range(A, space['X'].shape[1]))
        m = FTTransformer(num_idx, cat_spans, cfg['d'], cfg['layers'], 4, cfg['dropout'])
        lr, wd = cfg['lr'], 1e-5
    m = m.to(DEV)
    amp = kind == 'ftt' and DEV.type == 'cuda' and torch.cuda.is_bf16_supported()   # MoE and control train in fp32
    opt = torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    Xt = torch.tensor(Xtr, device=DEV)
    yt = torch.tensor(ytr, dtype=torch.float32, device=DEV)
    Tv = torch.tensor(Xv, device=DEV)
    Te = {k: torch.tensor(v, device=DEV) for k, v in (extra or {}).items()}
    pw = torch.tensor((1 - ytr.mean()) / ytr.mean(), dtype=torch.float32, device=DEV)
    g = torch.Generator(device=DEV).manual_seed(seed)
    n = len(ytr)
    best_ap, best = -1.0, None
    t0 = time.time()
    if DEV.type == 'cuda':
        torch.cuda.reset_peak_memory_stats()
    for ep in range(epochs):
        m.train()
        perm = torch.randperm(n, generator=g, device=DEV)
        for s in range(0, n - bs + 1, bs):
            idx = perm[s:s + bs]
            with torch.autocast('cuda', dtype=torch.bfloat16, enabled=amp and DEV.type == 'cuda'):
                logit, gate = m(Xt[idx])
            loss = loss_fn(cfg['loss'], logit.float(), yt[idx], pw)
            if gate is not None and cfg.get('lb', 0) > 0:
                loss = loss + cfg['lb'] * load_balance(gate.float())
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(m.parameters(), 1.0)
            opt.step()
        sched.step()
        m.eval()
        pv, _ = _scores(m, Tv, amp=amp)
        a = average_precision_score(yv, pv)
        if a > best_ap:
            best_ap = a
            ex, gt, t_inf = {}, None, None
            for k, T in Te.items():
                t1 = time.time()
                s_, g_ = _scores(m, T, amp=amp)
                if k == 'test':
                    t_inf, gt = time.time() - t1, g_
                ex[k] = s_
            best = (pv, ex, gt, ep + 1, t_inf)
    info = {'train_seconds': time.time() - t0, 'best_epoch': best[3], 'test_inference_seconds': best[4],
            'parameters': n_params(m),
            'peak_gpu_mb': (torch.cuda.max_memory_allocated() / 2 ** 20) if DEV.type == 'cuda' else None}
    del m, Xt, yt, Tv, Te
    if DEV.type == 'cuda':
        torch.cuda.empty_cache()
    return best[0], best[1], best[2], float(best_ap), info


# ------------------------------------------------------------------ fine-tuned MPNet
class TextAttr(nn.Module):
    def __init__(self, enc, n_attr, dropout=0.1):
        super().__init__()
        self.enc = enc
        h = enc.config.hidden_size
        self.head = nn.Sequential(nn.Linear(h + n_attr, 256), nn.GELU(), nn.Dropout(dropout), nn.Linear(256, 1))

    def forward(self, ids, att, a):
        hs = self.enc(input_ids=ids, attention_mask=att).last_hidden_state
        msk = att.unsqueeze(-1).to(hs.dtype)
        pooled = (hs * msk).sum(1) / msk.sum(1).clamp(min=1e-9)
        return self.head(torch.cat([pooled.float(), a], -1)).squeeze(-1)


def train_finetune(cfg, texts, A, idx_tr, idx_v, y, extra_idx=None, seed=42, bs=32, max_len=128,
                   model_id='sentence-transformers/all-mpnet-base-v2'):
    from transformers import AutoModel, AutoTokenizer, get_linear_schedule_with_warmup
    torch.manual_seed(seed)
    np.random.seed(seed)
    tok = AutoTokenizer.from_pretrained(model_id)
    enc = tok(texts, padding='max_length', truncation=True, max_length=max_len, return_tensors='pt')
    ids, att = enc['input_ids'], enc['attention_mask']
    At = torch.tensor(A, dtype=torch.float32)
    m = TextAttr(AutoModel.from_pretrained(model_id), A.shape[1]).to(DEV)
    ytr = y[idx_tr]
    pw = torch.tensor((1 - ytr.mean()) / ytr.mean(), dtype=torch.float32, device=DEV)
    if cfg.get('head_lr'):   # two learning-rate groups, as in Deep MoE: encoder at lr, head at head_lr
        opt = torch.optim.AdamW([{'params': m.enc.parameters(), 'lr': cfg['lr']},
                                 {'params': m.head.parameters(), 'lr': cfg['head_lr']}], weight_decay=0.01)
    else:
        opt = torch.optim.AdamW(m.parameters(), lr=cfg['lr'], weight_decay=0.01)
    steps = cfg['epochs'] * (len(idx_tr) // bs)
    sch = get_linear_schedule_with_warmup(opt, int(0.1 * steps), steps)
    rng = np.random.default_rng(seed)
    bf16 = torch.cuda.is_bf16_supported()
    amp_dtype = torch.bfloat16 if bf16 else torch.float16
    scaler = torch.amp.GradScaler('cuda', enabled=not bf16)

    def score(ix):
        m.eval()
        out = []
        with torch.no_grad():
            for s in range(0, len(ix), 64):
                b = ix[s:s + 64]
                with torch.autocast('cuda', dtype=amp_dtype):
                    lg = m(ids[b].to(DEV), att[b].to(DEV), At[b].to(DEV))
                out.append(torch.sigmoid(lg.float()).cpu().numpy())
        return np.concatenate(out)

    best_ap, best = -1.0, None
    t0 = time.time()
    torch.cuda.reset_peak_memory_stats()
    for ep in range(cfg['epochs']):
        m.train()
        perm = rng.permutation(idx_tr)
        for s in range(0, len(perm) - bs + 1, bs):
            b = perm[s:s + bs]
            with torch.autocast('cuda', dtype=amp_dtype):
                lg = m(ids[b].to(DEV), att[b].to(DEV), At[b].to(DEV))
            loss = loss_fn(cfg['loss'], lg.float(), torch.tensor(y[b], dtype=torch.float32, device=DEV), pw)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(m.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            sch.step()
        pv = score(idx_v)
        a = average_precision_score(y[idx_v], pv)
        print('    finetune epoch %d val AP %.4f (%.0fs)' % (ep + 1, a, time.time() - t0), flush=True)
        if a > best_ap:
            best_ap = a
            ex, t_inf = {}, None
            for k, ix in (extra_idx or {}).items():
                t1 = time.time()
                ex[k] = score(ix)
                if k == 'test':
                    t_inf = time.time() - t1
            best = (pv, ex, ep + 1, t_inf)
    info = {'train_seconds': time.time() - t0, 'best_epoch': best[2], 'test_inference_seconds': best[3],
            'parameters': n_params(m), 'peak_gpu_mb': torch.cuda.max_memory_allocated() / 2 ** 20}
    del m
    torch.cuda.empty_cache()
    return best[0], best[1], None, float(best_ap), info

