"""CPU-only autoregressive LM trainer under hard parameter and step budgets.

Constraints: <= 2,000 optimizer steps, <= 2,000,000 parameters, pure PyTorch.

Optimizers (--optim):
  adamw : AdamW (beta2=0.95) with weight decay on 2D hidden matrices only
  muon  : Muon on 2D hidden matrices + auxiliary AdamW on embeddings/norms
Shared: linear warmup + cosine decay, gradient clipping, gradient accumulation.

Example:
    python train.py --data data/train_corpus.txt --steps 2000 \
        --optim muon --lr 0.02 --aux_lr 3e-3 --batch 32 --out ckpt.pt
"""
import argparse
import math
import time

import torch

from model import GPT, Config
import tokenizer as tokenizer_mod
from muon import Muon

MAX_STEPS = 2000
MAX_PARAMS = 2_000_000


def get_batch(ids, block, batch, device):
    ix = torch.randint(len(ids) - block - 1, (batch,))
    x = torch.stack([ids[i:i + block] for i in ix])
    y = torch.stack([ids[i + 1:i + 1 + block] for i in ix])
    return x.to(device), y.to(device)


def lr_frac(step, warmup, total, min_frac):
    """Schedule multiplier in [min_frac, 1]: linear warmup then cosine decay."""
    if step < warmup:
        return (step + 1) / warmup
    t = (step - warmup) / max(1, total - warmup)
    return min_frac + 0.5 * (1 - min_frac) * (1 + math.cos(math.pi * t))


def build_optims(model, args):
    """Return list of (optimizer, base_lr). Schedule scales every base_lr."""
    if args.optim == "adamw":
        decay, no_decay = [], []
        for name, p in model.named_parameters():
            if p.dim() >= 2 and "tok_emb" not in name and "head" not in name:
                decay.append(p)
            else:
                no_decay.append(p)
        opt = torch.optim.AdamW(
            [{"params": decay, "weight_decay": args.weight_decay},
             {"params": no_decay, "weight_decay": 0.0}],
            lr=args.lr, betas=(0.9, 0.95), eps=1e-8)
        return [(opt, args.lr)]

    if args.optim == "muon":
        muon_p, aux_p = [], []
        for name, p in model.named_parameters():
            # 2D hidden matrices go to Muon; tied embedding + norms go to AdamW
            if p.dim() == 2 and "tok_emb" not in name and "head" not in name:
                muon_p.append(p)
            else:
                aux_p.append(p)
        m = Muon(muon_p, lr=args.lr, momentum=0.95, nesterov=True,
                 ns_steps=5, weight_decay=args.weight_decay)
        a = torch.optim.AdamW(aux_p, lr=args.aux_lr, betas=(0.9, 0.95),
                              weight_decay=0.0)
        print(f"  muon params: {sum(p.numel() for p in muon_p):,} "
              f"| adamw aux params: {sum(p.numel() for p in aux_p):,}")
        return [(m, args.lr), (a, args.aux_lr)]

    raise ValueError(args.optim)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--grad_accum", type=int, default=1)
    ap.add_argument("--optim", choices=["adamw", "muon"], default="muon")
    ap.add_argument("--lr", type=float, default=0.02,
                    help="peak lr (main optimizer). muon: 0.02; adamw: 2e-3")
    ap.add_argument("--aux_lr", type=float, default=3e-3,
                    help="peak lr for auxiliary AdamW on embeddings/norms (muon)")
    ap.add_argument("--min_frac", type=float, default=0.05,
                    help="final lr as a fraction of peak (cosine floor)")
    ap.add_argument("--warmup", type=int, default=100)
    ap.add_argument("--weight_decay", type=float, default=0.1)
    ap.add_argument("--clip", type=float, default=1.0)
    ap.add_argument("--n_layer", type=int, default=Config.n_layer)
    ap.add_argument("--n_head", type=int, default=Config.n_head)
    ap.add_argument("--n_embd", type=int, default=Config.n_embd)
    ap.add_argument("--mlp_hidden", type=int, default=Config.mlp_hidden)
    ap.add_argument("--block_size", type=int, default=Config.block_size)
    ap.add_argument("--dropout", type=float, default=Config.dropout)
    ap.add_argument("--split_qkv", action="store_true",
                    help="use separate Q/K/V projections for independent Muon orthogonalization")
    ap.add_argument("--seed", type=int, default=1337)
    ap.add_argument("--out", default="ckpt.pt")
    ap.add_argument("--log_every", type=int, default=100)
    args = ap.parse_args()
    assert args.steps <= MAX_STEPS, f"cap: max {MAX_STEPS} steps"
    torch.manual_seed(args.seed)
    device = "cpu"

    with open(args.data, encoding="utf-8") as f:
        text = f.read()
    tok = tokenizer_mod.load()
    ids = torch.tensor(tok.encode(text), dtype=torch.long)
    print(f"corpus: {len(text.encode('utf-8')):,} bytes -> {len(ids):,} tokens "
          f"(vocab {tok.vocab_size})")

    cfg = Config()
    cfg.vocab_size = tok.vocab_size
    cfg.n_layer = args.n_layer
    cfg.n_head = args.n_head
    cfg.n_embd = args.n_embd
    cfg.mlp_hidden = args.mlp_hidden
    cfg.block_size = args.block_size
    cfg.dropout = args.dropout
    cfg.split_qkv = args.split_qkv

    model = GPT(cfg).to(device)
    n = model.n_params()
    print(f"model: {n:,} params  |  optim: {args.optim}  |  split_qkv: {cfg.split_qkv}")
    assert n <= MAX_PARAMS, f"cap: max {MAX_PARAMS:,} params"
    tok_per_step = args.batch * args.grad_accum * cfg.block_size
    print(f"tokens/step: {tok_per_step:,}  "
          f"(~{tok_per_step * args.steps / len(ids):.1f} epochs)")

    optims = build_optims(model, args)

    model.train()
    t0 = time.time()
    losses = []
    for step in range(1, args.steps + 1):
        frac = lr_frac(step - 1, args.warmup, args.steps, args.min_frac)
        for opt, base in optims:
            for g in opt.param_groups:
                g["lr"] = base * frac
        for opt, _ in optims:
            opt.zero_grad(set_to_none=True)
        loss_acc = 0.0
        for _ in range(args.grad_accum):
            x, y = get_batch(ids, cfg.block_size, args.batch, device)
            _, loss = model(x, y)
            (loss / args.grad_accum).backward()
            loss_acc += loss.item() / args.grad_accum
        torch.nn.utils.clip_grad_norm_(model.parameters(), args.clip)
        for opt, _ in optims:
            opt.step()
        losses.append(loss_acc)
        if step % args.log_every == 0 or step == 1:
            avg = sum(losses[-args.log_every:]) / len(losses[-args.log_every:])
            print(f"step {step:5d}  loss {avg:.4f}  lr {optims[0][1]*frac:.2e}  "
                  f"({(time.time()-t0)/step*1000:.0f} ms/step)")

    torch.save({"model": model.state_dict(),
                "config": {k: getattr(cfg, k) for k in dir(cfg)
                           if not k.startswith("_")
                           and not callable(getattr(cfg, k))},
                "steps": args.steps,
                "optim": args.optim,
                "train_loss_curve": losses}, args.out)
    print(f"saved {args.out}  ({time.time()-t0:.0f}s total)")


if __name__ == "__main__":
    main()
