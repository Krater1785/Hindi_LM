### Run 1 — Baseline
* **Hypothesis:** None, just get a starting score.
* **What changed:** Nothing, starter code as is.
* **Dev BPB:** — / 2.3718
* **Conclusion:** Looking at the setup, the byte-level tokenizer stood out
  immediately, Hindi chars are ~3 UTF-8 bytes each, so the model wastes its
  whole context on a few words. Untied embeddings and constant LR also
  looked wasteful. Decided to fix all the obvious stuff in one go since I
  was short on time.

### Run 2 — BPE tokenizer + Llama-style architecture + LR schedule
* **Hypothesis:** BPE (vocab 2048) should give ~3x compression and be the
  single biggest win. Modern primitives (RoPE, RMSNorm, SwiGLU, tied
  weights) + AdamW with warmup/cosine should stack on top.

* **What changed:** Custom byte-level BPE (trained only on train_corpus.txt,
  byte fallback for arbitrary UTF-8). 5 layers, d_model 160, tied embeddings,
  no biases → 1,878,240 params. AdamW beta2=0.95, peak 2e-3, 100 warmup,
  cosine decay, clip 1.0.

* **Dev BPB:** 2.3718 / 1.6773

* **Conclusion:** Hypothesis was correct; big improvement. BPE compressed
  to 3.41 bytes/token and weight tying kept me under the 2M cap. Convergence
  was much faster and stable. But I noticed train loss was still falling at
  step 2000 (3.2595), so the model is step-starved, not capacity-starved.
  Before locking this in, one more try: add Muon and see what happens. It's
  an on-par optimizer on paper, but AdamW has been seen to overpower it in
  many setups, so this run is genuinely to find out which way it goes here.

### Run 3 — Muon on hidden matrices
* **Hypothesis:** Muon's orthogonalized updates should extract more progress
  per step than AdamW and steps are exactly what's capped.

* **What changed:** Pure-PyTorch Muon (5 Newton-Schulz iterations), only on
  2D hidden matrices (1,548,800 params, peak LR 0.02). Embeddings/norms
  stayed on auxiliary AdamW (329,440 params, peak 3e-3).

* **Dev BPB:** 1.6773 / 1.6698

* **Conclusion:** Muon won, but by less than the train loss gap suggested
  (3.2595 → 3.1851 train, only ~0.008 dev). So Muon optimizes faster but
  the model is hitting a data/capacity ceiling. Nice surprise: Newton-Schulz
  was basically free on CPU (~370 ms/step, same as AdamW) since the matrices
  are small. The dev-vs-train gap told me where to look next: feed it more
  tokens per step, since tokens aren't capped unlike steps.

### Run 4 — Batch 16 → 32
* **Hypothesis:** Loss never flattened in any run, so double the tokens/step
  (8,192, ~7.6 epochs) for free — no extra optimizer steps. Risk: overfitting
  past ~6 epochs on a 7.3MB corpus.

* **What changed:** --batch 32 only, everything else same as Run 3.

* **Dev BPB:** 1.6698 / 1.6411

* **Conclusion:** Hypothesis confirmed, this was the biggest single-run gain
  since the tokenizer. Train loss dropped from 3.1851 to 2.8413 and dev
  followed (1.6698 → 1.6411), so the overfitting risk at ~7.6 epochs didn't
  materialize, the model was simply token-starved. This also explains why
  Muon's win in Run 3 looked small on dev: the bottleneck at that point was
  data throughput, not optimization. Interestingly the gap vs the batch-16
  run *widened* in the late steps (around step 1700), which is
  the opposite of what overfitting would look like. Wall clock roughly
  doubled (~687 ms/step, 1375s total) but steps used stayed at exactly 2,000
  batch size is free under the caps, and it was the strongest lever left.

### If I had more time (planned Run 5+)
* **Spend the last 122K params:** SwiGLU hidden 432 → 482 (+120K, total
  1,998,240 of 2,000,000). After Run 4 fixed the token starvation, capacity
  looked like the next binding constraint, this was queued as Run 5 but I
  ran out of wall clock.

* **Muon LR bracket:** I only ever ran Muon at the default 0.02. Its optimum
  is reportedly sharper than AdamW's, so 0.015 / 0.03 brackets could find
  free bpb.

* **Batch 48–64:** batch 32 was a clean win with no overfitting signs, and
  tokens/step is uncapped, there may be more on the table before ~10+
  epochs starts to hurt on a 7.3MB corpus.

  Anyways tried something new today haven't really explored MUON on such a dataset before
