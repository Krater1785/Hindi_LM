# Experiment Log

All runs enforce the same hard budgets on a 7.3 MB mixed Hindi–English (Devanagari + Latin) corpus: **≤ 2,000 optimizer steps**, **≤ 2,000,000 parameters**, pure PyTorch on CPU, and zero pretrained weights. Every checkpoint is evaluated in **bits-per-byte (BPB)** with a lossless UTF-8 round-trip check.

| Run | Summary | Train Loss (step 2k) | Dev BPB | Δ Dev BPB |
| :---: | :--- | :---: | :---: | :---: |
| 1 | Raw UTF-8 byte baseline, untied embeddings, constant LR | — | `2.3718` | — |
| 2 | Byte-level BPE (2,048) + 5L Llama-style arch + AdamW cosine | `3.2595` | `1.6773` | `−0.6945` |
| 3 | Pure-PyTorch Muon (2D hidden matrices) + auxiliary AdamW | `3.1851` | `1.6698` | `−0.0075` |
| 4 | Batch size `16 → 32` (`8,192` tokens/step, ~7.6 epochs) | `2.8413` | **`1.6411`** | **`−0.0287`** |

---

### Run 1 — Baseline
* **Hypothesis:** Establish a reference score before changing tokenization, architecture, or optimization.
* **Configuration:** Raw UTF-8 byte tokenizer (`vocab_size=256`), untied embeddings, constant learning rate, 2,000 steps.
* **Dev BPB:** `2.3718`
* **Conclusion:** Byte-level tokenization is an immediate bottleneck on Devanagari text: each Hindi character spans ~3 UTF-8 bytes, so a 256-token window only covers a handful of words. Untied embeddings and a flat learning rate also waste parameter and step budget.

### Run 2 — Byte-Level BPE + Llama-Style Backbone + Cosine Schedule
* **Hypothesis:** A corpus-fit byte-level BPE tokenizer (`vocab_size=2048`) should deliver ~3× compression across Devanagari and Latin text and drive the largest single drop in BPB. Modern Transformer primitives (RoPE, RMSNorm, SwiGLU, tied weights, bias-free linears) and AdamW with warmup/cosine decay should stack on top.
* **Configuration:** Custom lossless byte-level BPE fit strictly on `train_corpus.txt` (256-byte fallback); 5 layers, `d_model=160`, `n_head=4`, `mlp_hidden=432`, `block_size=256`, tied embeddings, no biases (`1,878,240` params); AdamW (`beta2=0.95`, peak LR `2e-3`, 100-step linear warmup, cosine decay to 5%, grad clip `1.0`), batch 16.
* **Dev BPB:** `2.3718 → 1.6773` (`−0.6945`)
* **Conclusion:** BPE compressed the mixed Hindi–English corpus to `3.41 bytes/token`, and weight tying kept the 5-layer SwiGLU backbone under the 2M parameter cap. Training converged cleanly, but train loss was still falling steadily at step 2,000 (`3.2595`), indicating the model was step-starved rather than capacity-starved. Next test: swap AdamW on hidden matrices for Muon to see if orthogonalized updates extract more progress per step.

### Run 3 — Pure-PyTorch Muon on 2D Hidden Matrices
* **Hypothesis:** Because optimizer steps are capped at 2,000, orthogonalizing momentum updates with Muon should make better use of each step than element-wise AdamW.
* **Configuration:** Pure-PyTorch Muon (Nesterov momentum `0.95`, 5 quintic Newton–Schulz iterations, peak LR `0.02`, weight decay `0.1`) on all 2D hidden matrices (`1,548,800` params); auxiliary AdamW (`beta2=0.95`, peak LR `3e-3`, no weight decay) on tied embeddings and RMSNorm weights (`329,440` params). All other settings identical to Run 2.
* **Dev BPB:** `1.6773 → 1.6698` (`−0.0075`)
* **Conclusion:** Muon beat AdamW at effectively identical CPU step latency (~`370 ms/step`, since the 2D matrices are small enough for 5 Newton–Schulz iterations to be cheap). However, dev BPB improved by far less than the train-loss drop (`3.2595 → 3.1851`) suggested. That divergence pointed to a data-throughput bottleneck rather than optimization: steps are capped, but tokens per step are not.

### Run 4 — Batch Size 16 → 32
* **Hypothesis:** Since loss never plateaued in Runs 2–3, doubling tokens per step (`4,096 → 8,192`, ~7.6 epochs over the 7.3 MB corpus) should feed more signal without exceeding 2,000 steps. Main risk: multi-epoch overfitting past ~6 epochs.
* **Configuration:** `--batch 32` only; identical model, tokenizer, and Muon + auxiliary AdamW recipe as Run 3.
* **Dev BPB:** `1.6698 → 1.6411` (`−0.0287`)
* **Conclusion:** Confirmed—this was the largest single-variable gain after tokenization. Train loss dropped from `3.1851` to `2.8413` and dev BPB tracked it down to `1.6411`. Notably, the validation gap over the batch-16 run widened in the late steps (around step 1,700), ruling out overfitting at ~7.6 epochs and confirming Run 3 was token-starved. Wall-clock time roughly doubled (~`687 ms/step`, `1,375 s` total) while remaining at exactly 2,000 optimizer steps.

---

### Planned Follow-Up Ablations
* **Use the remaining 121,760 parameters + split QKV:** Increase SwiGLU width from `432` to `482` (`1,998,240 / 2,000,000` params) and separate `Wq`/`Wk`/`Wv` (`--mlp_hidden 482 --split_qkv`) so Muon orthogonalizes attention projections independently instead of jointly on a fused `(480, 160)` matrix.
* **Isolate tokenization vs. architecture:** Run a BPE-only baseline ablation to cleanly separate the `−0.6945` BPB jump in Run 2 into tokenization vs. Llama-style primitives and cosine scheduling.
* **Muon LR sweep:** Only the default peak LR of `0.02` was tested; bracketing `0.015` and `0.03` may yield additional gain given Muon's sharper LR sensitivity.
* **Batch 48–64 & vocab 4,096:** Probe where multi-epoch overfitting begins past ~10 epochs on 7.3 MB, and measure the compression-vs-embedding-budget tradeoff at larger vocabularies.
