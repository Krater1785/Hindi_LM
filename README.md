# Budget-Constrained Hindi–English Language Model

A compact autoregressive Transformer trained from scratch on CPU in pure PyTorch under hard constraints: **≤ 2,000 optimizer steps**, **≤ 2,000,000 parameters**, and **zero pretrained weights**. Evaluated in **bits-per-byte (BPB)** on a 7.3 MB mixed-script Hindi–English (Devanagari + Latin) corpus.

## Results Summary

| Run | Configuration | Params | Steps | Dev BPB | Δ vs. Prev |
| :---: | :--- | :---: | :---: | :---: | :---: |
| 1 | Baseline (raw UTF-8 byte tokenizer, constant LR) | — | 2,000 | `2.3718` | — |
| 2 | Byte-level BPE (2,048) + Llama-style arch + AdamW cosine schedule | 1,878,240 | 2,000 | `1.6773` | `−0.6945` |
| 3 | Muon on 2D hidden matrices + auxiliary AdamW (embeddings/norms) | 1,878,240 | 2,000 | `1.6698` | `−0.0075` |
| 4 | Batch size `16 → 32` (8,192 tokens/step, resolves token starvation) | 1,878,240 | 2,000 | **`1.6411`** | **`−0.0287`** |

Overall reduction: **`2.3718 → 1.6411` BPB (−30.8%)** in ~23 minutes of CPU training (`~687 ms/step`, `1,375 s` total).

## Key Design Decisions

Everything follows from one binding constraint: **optimizer steps are capped at 2,000, while tokens per step are not.**

* **Lossless Mixed-Script Byte-Level BPE (`tokenizer.py`, `bpe.json`):** Devanagari characters require 3 UTF-8 bytes each, so raw byte tokenization wastes the 256-token context window on a few words. Training a 2,048-vocab byte-level BPE strictly on the training split (with 256-byte fallback for exact UTF-8 round-tripping) compresses the mixed Hindi–English corpus to **3.41 bytes/token**, tripling the effective text seen per optimizer step.
* **Parameter-Efficient Backbone (`model.py`):** 5-layer Transformer (`d_model=160`, `4` heads, `block_size=256`) using **RoPE** (no learned position table), pre-norm **RMSNorm**, **SwiGLU** (`mlp_hidden=432`), bias-free linear layers, tied input/output embeddings, and $1/\sqrt{2L}$ residual projection scaling (`1,878,240` total parameters).
* **Split Optimizer — Pure-PyTorch Muon + Auxiliary AdamW (`muon.py`, `train.py`):** Applies **Muon** (Nesterov momentum orthogonalized via 5 quintic Newton–Schulz iterations, peak LR `0.02`, weight decay `0.1`) to all `1,548,800` 2D hidden-matrix parameters, paired with auxiliary **AdamW** ($\beta_2=0.95$, peak LR `3e-3`) on the `329,440` embedding and norm parameters. At this matrix scale, Newton–Schulz runs at virtually the same CPU latency as AdamW (`~370 ms/step` at batch 16).
* **Diagnosing Token Starvation (`Run 3 → Run 4`):** In Run 3, Muon cut training loss sharply (`3.2595 → 3.1851`) while validation BPB barely moved (`1.6773 → 1.6698`), indicating data throughput—not optimization—was the bottleneck. Doubling batch size from `16` to `32` (`8,192` tokens/step, ~7.6 epochs) delivered the largest single-variable gain after tokenization (`−0.0287` BPB) with no late-stage overfitting.

## Project Structure

```text
.
├── model.py        # Compact Transformer (RoPE, RMSNorm, SwiGLU, tied weights, optional split QKV)
├── muon.py         # Pure-PyTorch Muon optimizer (5-step quintic Newton–Schulz orthogonalization)
├── tokenizer.py    # Lossless byte-level BPE trainer and encoder/decoder
├── bpe.json        # Trained 2,048-token merge table (fit on train split only)
├── train.py        # CPU training loop with warmup + cosine decay and CLI architecture flags
├── evaluate.py     # 50%-overlap sliding-window bits-per-byte (BPB) evaluator with round-trip check
├── summary.html    # Visual summary dashboard of runs and architecture
└── README.md
