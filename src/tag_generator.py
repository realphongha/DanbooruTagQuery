"""DanbooruTagGenerator: tiny decoder-only LM over tag sets.

Tokens = 11,424 tags (+ EOS, PAD, BOS). Sequences are tag *sets* presented
in random order (shuffle augmentation each epoch) + EOS at the end, so the
model learns order-free set completion: prompt with any seed subset,
generate the rest until EOS. No positional encoding (order is nuisance),
gain-free QK RMSNorm, pre-norm RMSNorm, SwiGLU, tied embeddings.
"""
from __future__ import annotations
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

class RMSNorm(nn.Module):
    def __init__(self, dim, eps=1e-6, affine=True):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim)) if affine else None
        self.eps = eps
    def forward(self, x):
        r = torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + self.eps)
        y = x.float() * r
        if self.weight is not None:
            y = y * self.weight
        return y.to(x.dtype)

class Attention(nn.Module):
    def __init__(self, d, heads):
        super().__init__()
        self.h, self.hd = heads, d // heads
        self.q = nn.Linear(d, d, bias=False); self.k = nn.Linear(d, d, bias=False)
        self.v = nn.Linear(d, d, bias=False); self.o = nn.Linear(d, d, bias=False)
        self.qk_norm = RMSNorm(self.hd, affine=False)
    def forward(self, x, attn_mask=None):
        B, T, _ = x.shape
        q = self.q(x).view(B, T, self.h, self.hd); k = self.k(x).view(B, T, self.h, self.hd); v = self.v(x).view(B, T, self.h, self.hd)
        q, k = self.qk_norm(q), self.qk_norm(k)  # gain-free QK-norm
        y = F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), attn_mask=attn_mask, is_causal=attn_mask is None)
        return self.o(y.transpose(1, 2).contiguous().view(B, T, -1))

class Block(nn.Module):
    def __init__(self, d, heads, ff):
        super().__init__()
        self.n1 = RMSNorm(d); self.attn = Attention(d, heads)
        self.n2 = RMSNorm(d)
        self.gate = nn.Linear(d, ff, bias=False); self.up = nn.Linear(d, ff, bias=False); self.down = nn.Linear(ff, d, bias=False)
    def forward(self, x, attn_mask=None):
        x = x + self.attn(self.n1(x), attn_mask=attn_mask)
        h = self.n2(x)
        x = x + self.down(F.silu(self.gate(h)) * self.up(h))
        return x

class DanbooruTagGenerator(nn.Module):
    def __init__(self, vocab_size, d=384, layers=6, heads=6, ff=1024, pad_id=None):
        super().__init__()
        self.vocab_size, self.d = vocab_size, d
        self.emb = nn.Embedding(vocab_size, d, padding_idx=pad_id)
        self.blocks = nn.ModuleList(Block(d, heads, ff) for _ in range(layers))
        self.norm = RMSNorm(d)
        self.apply(self._init)
    def _init(self, m):
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, std=0.02)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, std=0.02)
            if m.padding_idx is not None:
                nn.init.zeros_(m.weight[m.padding_idx])
    def forward(self, x, attn_mask=None):
        h = self.emb(x)
        for b in self.blocks:
            h = b(h, attn_mask=attn_mask)
        return F.linear(self.norm(h), self.emb.weight)  # tied head
    def config(self):
        return dict(vocab_size=self.vocab_size, d=self.d)

def count_params(m):
    return sum(p.numel() for p in m.parameters())
