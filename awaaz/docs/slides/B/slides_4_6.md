# Member B Slide Notes (Slides 4, 6)
<!-- Owner: B. Final deck: docs/presentation.pptx (rebuild with docs/slides/C/build_presentation.py). -->

## Slide 4 — Model

**Title:** One encoder, four codes, one decoder

- **Encoder:** frozen `microsoft/wavlm-base-plus` in eval mode, 50 frames per second (`T = floor((N - 400) / 320) + 1`); only heads, decoder and probes are trained.
- **Four heads/codes** from the same WavLM frames:
  - `content`: `(T,)` int64, 29 classes (blank + `a-z` + apostrophe), one character per frame, CTC loss;
  - `speaker`: `(192,)` float32, attentive pooling + linear;
  - `style`: `(64,)` float32, attentive pooling + linear;
  - `room`: `(64,)` float32, attentive pooling + linear.
- **Mel decoder:** content embeddings + projected speaker/style/room → two 5-wide conv blocks → linear resample 50 Hz → 62.5 Hz → `(80, ceil(T * 320 / 256))` log-mel in HiFi-GAN's format.
- **Interface:** `encode(wav)` → four codes; `decode(codes)` → mel; `swap_codes(a, b, factor)` → clean swapped code dict; `text_to_ids` / `greedy_decode` / `ids_to_text` handle transcripts.
- **Shape contract:** decoder mel is 1–2 frames shorter than `audio.mel(wav)` because WavLM drops the first 400 samples; training trims both to the shorter length.
- **Checkpoints:** `model.trainable_state()` stores heads + decoder + probes only; `load_weights()` restores them; `get_model()` resolves `AWAZ_CHECKPOINT` → `configs/app.yaml` (`ckpt/latest.pt`) and warns when missing.

## Slide 6 — Training and Disentanglement

**Title:** Disentanglement objective and three run recipes

- **Objective weights in `final` / `train.yaml`:**
  - Mel L1 `1.0` — reconstruction against `audio.mel(wav)`
  - CTC `0.5` — content logits vs transcript
  - Pair consistency `0.5` — shared factors match across each pair (content logits trimmed to shorter sequence)
  - Adversarial probes `0.05` — 12 small MLP probes with `gradient_reverse`; probes predict, code heads hide; linearly ramped over 2,000 steps
  - Cross-covariance `0.05` — standardise codes in batch, penalise mean squared cross-covariance between every code pair; same ramp
- **Run configs:**
  - `configs/train_baseline.yaml`: consistency 0, adversarial 0, cross-covariance 0 (mel + CTC only)
  - `configs/train_v1.yaml`: consistency 0.5, adversarial 0, cross-covariance 0
  - `configs/train_final.yaml`: consistency 0.5, adversarial 0.05, cross-covariance 0.05
- **Optimisation:** AdamW (lr 3e-4, weight decay 0.01), 500-step warmup + cosine decay, gradient clipping 1.0, batch of 8 pairs, 30 epochs.
- **Artifacts:** `ckpt/<run>/{last.pt,best.pt,log.jsonl}`, resumable with `--resume`; checkpoint also stores probes, optimizer, scheduler, epoch/step, best validation loss, config and run name.
- **Tests:** `tests/test_model.py` covers model, losses, checkpoint loading and one full optimizer step on two synthetic pairs with the real `audio.mel`.
- **Status:** data prepared and `v1` and `final` trained on a Colab T4 GPU; `baseline` and test-split evaluation pending.
