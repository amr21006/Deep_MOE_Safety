"""
Deep MoE: a fine-tuned MPNet encoder over the masked narrative, one token per attribute group, one self-attention block,
a dense softmax gate and K expert networks.

design 'expert_attention'  Deep MoE: every expert reads the narrative through its own attention query; with K = 1 it is the
                       single-expert control
design 'pooled_head'     pooled head: all experts read one mean-pooled narrative vector; with K = 1 it is the single expert
                       with a pooled head
"""
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import average_precision_score

DEV = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
BF16 = DEV.type == 'cuda' and torch.cuda.is_bf16_supported()
AMP_DTYPE = torch.bfloat16 if BF16 else torch.float16
MODEL_ID = 'sentence-transformers/all-mpnet-base-v2'


class PooledHead(nn.Module):
    """Attribute and narrative tokens, one attention block, and experts on one mean-pooled narrative vector."""

    def __init__(self, enc, attr_spans, cfg):
        super().__init__()
        d, K, dr, H = cfg['d'], cfg['K'], cfg['dropout'], cfg['hidden']
        self.enc, self.attr_spans, self.K, self.tau = enc, attr_spans, K, cfg.get('tau', 1.0)
        self.attr_proj = nn.ModuleList([nn.Linear(b - a, d) for a, b in attr_spans])
        self.text_proj = nn.Linear(enc.config.hidden_size, d)
        self.slot = nn.Parameter(torch.randn(1, len(attr_spans) + 1, d) * 0.02)
        self.norm0 = nn.LayerNorm(d)
        self.attn = nn.MultiheadAttention(d, 4, dropout=dr, batch_first=True)
        self.norm1 = nn.LayerNorm(d)
        self.ff = nn.Sequential(nn.Linear(d, 2 * d), nn.GELU(), nn.Dropout(dr), nn.Linear(2 * d, d))
        self.norm2 = nn.LayerNorm(d)
        zdim = d * (len(attr_spans) + 1)
        self.experts = nn.ModuleList([nn.Sequential(
            nn.Linear(zdim, H), nn.LayerNorm(H), nn.SiLU(), nn.Dropout(dr),
            nn.Linear(H, H // 2), nn.SiLU(), nn.Dropout(dr), nn.Linear(H // 2, 1)) for _ in range(K)])
        if K > 1:
            self.gate = nn.Sequential(nn.Linear(zdim, 96), nn.SiLU(), nn.Dropout(dr), nn.Linear(96, K))

    def tokens(self, ids, att, a):
        """Attribute tokens and narrative tokens after the attention block."""
        t = self.text_proj(self.enc(input_ids=ids, attention_mask=att).last_hidden_state.float())
        at = torch.stack([p(a[:, x:y]) for p, (x, y) in zip(self.attr_proj, self.attr_spans)], 1)
        B, L, na = t.shape[0], t.shape[1], at.shape[1]
        slots = torch.cat([self.slot[:, :-1].expand(B, -1, -1), self.slot[:, -1:].expand(B, L, -1)], 1)
        h = self.norm0(torch.cat([at, t], 1) + slots)
        pad = torch.cat([torch.zeros(B, na, dtype=torch.bool, device=ids.device), att == 0], 1)
        o, _ = self.attn(h, h, h, key_padding_mask=pad, need_weights=False)
        h = self.norm1(h + o)
        h = self.norm2(h + self.ff(h))
        return h[:, :na].flatten(1), h[:, na:]

    def expert_logits(self, attrs, txt, att, z):
        return torch.cat([e(z) for e in self.experts], -1)

    def forward(self, ids, att, a):
        attrs, txt = self.tokens(ids, att, a)
        m = att.unsqueeze(-1).float()
        z = torch.cat([attrs, (txt * m).sum(1) / m.sum(1).clamp(min=1)], -1)
        logits = self.expert_logits(attrs, txt, att, z)
        if self.K == 1:
            return logits.squeeze(-1), None
        return self.mix(F.softmax(self.gate(z) / self.tau, -1), logits)

    def mix(self, g, logits):
        g = g / g.sum(-1, keepdim=True).clamp(min=1e-9)
        return (g * logits).sum(-1), g


class DeepMoE(PooledHead):
    """Each expert pools the narrative tokens with its own attention query and reads the attribute tokens beside them."""

    def __init__(self, enc, attr_spans, cfg):
        nn.Module.__init__(self)
        d, K, dr, H = cfg['d'], cfg['K'], cfg['dropout'], cfg['hidden']
        self.enc, self.attr_spans, self.K, self.tau = enc, attr_spans, K, cfg.get('tau', 1.0)
        self.attr_proj = nn.ModuleList([nn.Linear(b - a, d) for a, b in attr_spans])
        self.text_proj = nn.Linear(enc.config.hidden_size, d)
        self.slot = nn.Parameter(torch.randn(1, len(attr_spans) + 1, d) * 0.02)
        self.norm0 = nn.LayerNorm(d)
        self.attn = nn.MultiheadAttention(d, 4, dropout=dr, batch_first=True)
        self.norm1 = nn.LayerNorm(d)
        self.ff = nn.Sequential(nn.Linear(d, 2 * d), nn.GELU(), nn.Dropout(dr), nn.Linear(2 * d, d))
        self.norm2 = nn.LayerNorm(d)
        zdim = d * (len(attr_spans) + 1)
        self.queries = nn.Parameter(torch.randn(K, d) * 0.02)
        self.experts = nn.ModuleList([nn.Sequential(nn.Linear(zdim, H), nn.LayerNorm(H), nn.SiLU(), nn.Dropout(dr),
                                                    nn.Linear(H, 1)) for _ in range(K)])
        if K > 1:
            self.gate = nn.Sequential(nn.Linear(zdim, 96), nn.SiLU(), nn.Dropout(dr), nn.Linear(96, K))

    def expert_logits(self, attrs, txt, att, z):
        s = torch.einsum('bld,kd->bkl', txt, self.queries) / (txt.shape[-1] ** 0.5)
        w = F.softmax(s.masked_fill((att == 0).unsqueeze(1), -1e4), -1)      # what each expert reads
        pooled = torch.einsum('bkl,bld->bkd', w, txt)
        return torch.cat([e(torch.cat([attrs, pooled[:, k]], -1)) for k, e in enumerate(self.experts)], -1)

    def mix(self, g, logits):
        return (g * logits).sum(-1), g


DESIGNS = {'expert_attention': DeepMoE, 'pooled_head': PooledHead}


def train(cfg, data, idx_tr, idx_v, idx_test=None, seed=42, bs=32, encoder=None):
    """data: ids and att (token tensors), A (attributes), attr_spans, y. Keeps the epoch with the highest average
    precision on idx_v. Returns the scores on idx_v, the scores and gate weights on idx_test, that average precision
    and a record of the run."""
    from transformers import AutoModel, get_linear_schedule_with_warmup
    torch.manual_seed(seed)
    np.random.seed(seed)
    enc = encoder() if encoder else AutoModel.from_pretrained(MODEL_ID)
    m = DESIGNS[cfg['design']](enc, data['attr_spans'], cfg).to(DEV)
    enc_ids = {id(p) for p in m.enc.parameters()}
    opt = torch.optim.AdamW([{'params': list(m.enc.parameters()), 'lr': cfg['lr']},
                             {'params': [p for p in m.parameters() if id(p) not in enc_ids], 'lr': cfg['head_lr']}],
                            weight_decay=0.01)
    steps = cfg['epochs'] * (len(idx_tr) // bs)
    sch = get_linear_schedule_with_warmup(opt, int(0.1 * steps), steps)
    y, ids, att, A = data['y'], data['ids'], data['att'], data['A']

    def batch(b):
        n = int(att[b].sum(1).max())                 # padding beyond the longest narrative of the batch is dropped
        return ids[b][:, :n].to(DEV), att[b][:, :n].to(DEV), torch.tensor(A[b], dtype=torch.float32, device=DEV)

    def score(ix):
        m.eval()
        out, gates = [], []
        with torch.no_grad():
            for s in range(0, len(ix), 128):
                with torch.autocast('cuda', dtype=AMP_DTYPE, enabled=DEV.type == 'cuda'):
                    lg, g = m(*batch(ix[s:s + 128]))
                out.append(torch.sigmoid(lg.float()).cpu().numpy())
                if g is not None:
                    gates.append(g.float().cpu().numpy())
        return np.concatenate(out), (np.concatenate(gates) if gates else None)

    rng = np.random.default_rng(seed)
    scaler = torch.amp.GradScaler('cuda', enabled=DEV.type == 'cuda' and not BF16)
    best, best_ap, hist, t0 = None, -1.0, [], time.time()
    if DEV.type == 'cuda':
        torch.cuda.reset_peak_memory_stats()
    for ep in range(cfg['epochs']):
        m.train()
        perm = rng.permutation(idx_tr)
        for s in range(0, len(perm) - bs + 1, bs):
            b = perm[s:s + bs]
            with torch.autocast('cuda', dtype=AMP_DTYPE, enabled=DEV.type == 'cuda'):
                lg, _ = m(*batch(b))
            loss = F.binary_cross_entropy_with_logits(lg.float(), torch.tensor(y[b], dtype=torch.float32, device=DEV))
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(m.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            sch.step()
        pv, _ = score(idx_v)
        ap = float(average_precision_score(y[idx_v], pv))
        hist.append(ap)
        print('      epoch %d average precision %.4f (%.0fs)' % (ep + 1, ap, time.time() - t0), flush=True)
        if ap > best_ap:
            pt, gt = score(idx_test) if idx_test is not None else (None, None)
            best_ap, best = ap, (pv, pt, gt, ep + 1)
    info = {'train_seconds': time.time() - t0, 'best_epoch': best[3], 'val_AP_by_epoch': hist,
            'parameters': int(sum(p.numel() for p in m.parameters())),
            'peak_gpu_mb': (torch.cuda.max_memory_allocated() / 2 ** 20) if DEV.type == 'cuda' else None}
    return best[0], best[1], best[2], best_ap, info
