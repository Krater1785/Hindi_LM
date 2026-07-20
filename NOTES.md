Best config: 5-layer Llama-style transformer (d_model 160, RoPE, RMSNorm,
SwiGLU, tied embeddings) — 1,878,240 params, 2,000 steps, Muon (LR 0.02) on
hidden matrices + aux AdamW (3e-3) on embeddings/norms, batch 32, warmup +
cosine decay. Dev BPB: 1.6411 (baseline 2.3718).

Why it works: BPE (vocab 2048, byte fallback) compresses to 3.41 bytes/token,
so each capped step sees ~3.4x more text than byte-level. 
Muon's orthogonalized updates extract more per step, and steps are the scarce
resource. Tokens/step is uncapped, so batch 32 (~7.6 epochs) fixed the
undertraining for free. Compress the text, tie the weights, make every step
count.
