# Member B Slides Content (Slides 5, 6)
<!-- Owner: B — drop into C's slide template when joining -->

## Slide 5 — Model

**Title:** One Encoder, Four Codes, One Decoder

**Bullet points:**
- **Encoder:** frozen `microsoft/wavlm-base-plus` in eval mode, 50 frames per second (`T = floor((N - 400) / 320) + 1`); only the heads, decoder and probes are trained.
- **Four codes** from the same WavLM frames:
  - `content`: 29 classes (CTC blank + `" abcdefghijklmnopqrstuvwxyz'"`), one character per frame, CTC loss;
  - `speaker` (192), `style` (64), `room` (64): attentive pooling over time + linear layer.
- **Mel decoder:** content embeddings + a linear projection of speaker/style/room → two 5-wide conv blocks → linear resample from 50 Hz to 62.5 Hz; output `(80, frames)` log-mel in HiFi-GAN's settings.
- **Interface:** `encode(wav)` → four codes · `decode(codes)` → mel · `swap_codes(a, b, factor)` → clean code dict for the swapped input; `text_to_ids` / `greedy_decode` / `ids_to_text` handle transcripts.
- **Contract:** the decoder mel is 1–2 frames shorter than `audio.mel()` because WavLM drops the first 400 samples; the loss trims to the shorter of the two.

**Visual:** block diagram (WavLM → four heads → mel decoder → HiFi-GAN) with the shape of each code.

---

## Slide 6 — Training and Disentanglement

**Title:** Training on Single-Factor Pairs

**Bullet points:**
- **Pairs:** A's `get_pairs` returns pairs that share three factors and differ in one; training iterates pairs, with `batch_size: 8` pairs per optimizer step.
- **Objective:**
  - Mel L1 `decode(encode(wav))` vs `audio.mel(wav)` — weight 1.0
  - CTC on content logits — `ctc_weight` 0.5
  - Pair consistency: L1 between the codes of the shared factors — `consistency_weight` 0.5
  - Adversarial probes — `adv_weight` 0.05, linear ramp over `ramp_steps` 2000
  - Cross-covariance between every pair of codes in the batch — `cross_cov_weight` 0.05, same ramp
- **Gradient reversal:** 12 small MLP probes read one code and try to predict another factor; identity forward, negated gradient backward, so probes learn to predict while the heads learn to hide.
- **Optimisation:** AdamW (lr 3e-4, weight decay 0.01), 500-step warmup + cosine decay, gradient clipping 1.0; per run `ckpt/<run-name>/{last.pt,best.pt,log.jsonl}`, resumable with `--resume` (`baseline`, `v1`, `final`).
- **Verified:** `tests/test_model.py` covers the model, losses and checkpoint loading, including one full optimizer step on two synthetic pairs with the real `audio.mel`; **status:** data prepared and `v1` and `final` trained on a Colab T4 GPU; `baseline` and test-split evaluation pending.

**Visual:** objective table with weights + gradient-reversal probe diagram.
