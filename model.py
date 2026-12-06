"""Compact autoregressive Transformer: RoPE, RMSNorm, SwiGLU MLP, tied
embeddings, bias-free linears, and scaled residual init. Pure PyTorch.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class Config:
    vocab_size = 2048     # matches BPE tokenizer (bpe.json)
    block_size = 256
    n_layer = 5
    n_head = 4
    n_embd = 160
    mlp_hidden = 432      # SwiGLU hidden (~2/3 * 4d)
    dropout = 0.0
    tie_weights = True
    split_qkv = False     # True: separate Wq/Wk/Wv for independent Muon updates


class RMSNorm(nn.Module):
    def __init__(self, dim, eps=1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x):
        return self.weight * x * torch.rsqrt(
            x.pow(2).mean(-1, keepdim=True) + self.eps)


def apply_rope(x, cos, sin):
    # x: (B, nh, T, hd) with even hd
    T = x.size(2)
    c, s = cos[:T].view(1, 1, T, -1), sin[:T].view(1, 1, T, -1)
    x1, x2 = x[..., ::2], x[..., 1::2]
    return torch.stack((x1 * c - x2 * s, x1 * s + x2 * c), dim=-1).flatten(-2)


class SelfAttention(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.n_head = cfg.n_head
        self.dropout = cfg.dropout
        self.split_qkv = getattr(cfg, "split_qkv", False)
        if self.split_qkv:
            self.wq = nn.Linear(cfg.n_embd, cfg.n_embd, bias=False)
            self.wk = nn.Linear(cfg.n_embd, cfg.n_embd, bias=False)
            self.wv = nn.Linear(cfg.n_embd, cfg.n_embd, bias=False)
        else:
            self.qkv = nn.Linear(cfg.n_embd, 3 * cfg.n_embd, bias=False)
        self.proj = nn.Linear(cfg.n_embd, cfg.n_embd, bias=False)
        self.drop = nn.Dropout(cfg.dropout)

    def forward(self, x, cos, sin):
        B, T, C = x.shape
        if self.split_qkv:
            q, k, v = self.wq(x), self.wk(x), self.wv(x)
        else:
            q, k, v = self.qkv(x).split(C, dim=2)
        q = q.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)
        k = k.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)
        v = v.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)
        q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)
        drop_p = self.dropout if self.training else 0.0
        y = F.scaled_dot_product_attention(q, k, v, dropout_p=drop_p, is_causal=True)
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        return self.drop(self.proj(y))


class SwiGLU(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        h = cfg.mlp_hidden
        self.w1 = nn.Linear(cfg.n_embd, h, bias=False)   # gate
        self.w2 = nn.Linear(cfg.n_embd, h, bias=False)   # value
        self.w3 = nn.Linear(h, cfg.n_embd, bias=False)   # down (residual)
        self.drop = nn.Dropout(cfg.dropout)

    def forward(self, x):
        return self.drop(self.w3(F.silu(self.w1(x)) * self.w2(x)))


class Block(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.ln1 = RMSNorm(cfg.n_embd)
        self.attn = SelfAttention(cfg)
        self.ln2 = RMSNorm(cfg.n_embd)
        self.mlp = SwiGLU(cfg)

    def forward(self, x, cos, sin):
        x = x + self.attn(self.ln1(x), cos, sin)
        x = x + self.mlp(self.ln2(x))
        return x


class GPT(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        assert cfg.n_embd % cfg.n_head == 0, "n_embd must be divisible by n_head"
        hd = cfg.n_embd // cfg.n_head
        assert hd % 2 == 0, "head dim must be even for RoPE"
        self.cfg = cfg
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.n_embd)
        self.drop = nn.Dropout(cfg.dropout)
        self.blocks = nn.ModuleList(Block(cfg) for _ in range(cfg.n_layer))
        self.ln_f = RMSNorm(cfg.n_embd)
        self.head = nn.Linear(cfg.n_embd, cfg.vocab_size, bias=False)
        # RoPE cache (rebuilt dynamically, not stored in checkpoint)
        inv = 1.0 / (10000.0 ** (torch.arange(0, hd, 2).float() / hd))
        t = torch.arange(cfg.block_size).float()
        freqs = torch.outer(t, inv)
        self.register_buffer("rope_cos", torch.cos(freqs), persistent=False)
        self.register_buffer("rope_sin", torch.sin(freqs), persistent=False)
        # GPT-2 style init, tie weights after init, then scale residual projections
        self.apply(self._init)
        if cfg.tie_weights:
            self.head.weight = self.tok_emb.weight
        scale = 1.0 / math.sqrt(2 * cfg.n_layer)
        for blk in self.blocks:
            with torch.no_grad():
                blk.attn.proj.weight.mul_(scale)
                blk.mlp.w3.weight.mul_(scale)

    def _init(self, m):
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)
            if isinstance(m, nn.Linear) and m.bias is not None:
                nn.init.zeros_(m.bias)

    def forward(self, idx, targets=None):
        x = self.drop(self.tok_emb(idx))
        for blk in self.blocks:
            x = blk(x, self.rope_cos, self.rope_sin)
        logits = self.head(self.ln_f(x))
        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)),
                                   targets.reshape(-1))
        return logits, loss

    def n_params(self):
        return sum(p.numel() for p in self.parameters())
