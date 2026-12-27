# Model and training (Owner: B)

`src/model.py`, `src/losses.py` and `src/train.py` turn a 16 kHz waveform into four
codes and rebuild the mel-spectrogram from them; C's `vocode()` turns that mel back
into audio. Sizes, vocabulary and weights live in `configs/train.yaml`, and the exact
interface contract is in [`docs/ARCHITECTURE.md`](../ARCHITECTURE.md).

## Architecture

1. **Encoder**: frozen `microsoft/wavlm-base-plus` kept in eval mode, 50 frames per
   second (`T = floor((N - 400) / 320) + 1` for `N` samples).
2. **Four heads** on the WavLM frames:
   - **content**: linear layer to 29 classes (CTC blank `0` plus
     `" abcdefghijklmnopqrstuvwxyz'"`), one character per frame, trained with CTC;
   - **speaker** (192), **style** (64) and **room** (64): learned attentive pooling
     over time followed by a linear layer.
3. **Mel decoder**: content ids are embedded, concatenated with a linear projection of
   the speaker, style and room vectors, passed through two 5-wide conv blocks and
   linearly resampled from 50 Hz to the 62.5 Hz mel rate (`hop 256`). The output is an
   `(80, frames)` log-mel in the HiFi-GAN settings.

`encode(wav)` returns the four codes and `decode(codes)` returns the mel;
`model.swap_codes(a, b, factor)` replaces one factor and feeds `decode`.
`model.text_to_ids`, `model.ids_to_text` and `model.greedy_decode` handle transcripts.

## Objective

Training consumes A's single-factor pairs (`src.data.get_pairs`). A pair shares three
factors and differs in one, so every step sees the same content in two voices, styles
or rooms, or the same voice, style and room on two sentences.

| Term | Weight | Purpose |
|---|---|---|
| Mel L1 (`decode(encode(wav))` vs `audio.mel(wav)`, trimmed to the shorter) | 1.0 | reconstruction |
| CTC on content logits | `ctc_weight` 0.5 | content transcription |
| Pair consistency: L1 between the codes of the shared factors | `consistency_weight` 0.5 | shared factors stay put |
| Adversarial probes: 12 small MLPs, each reading one code through a gradient reversal layer | `adv_weight` 0.05 | each code hides the other factors |
| Cross-covariance between every pair of codes in the batch | `cross_cov_weight` 0.05 | codes are linearly decorrelated |

The adversarial and cross-covariance weights ramp linearly from 0 over `ramp_steps`
(2000) optimizer steps, so the heads first learn useful codes and are then pushed
apart. Probe class labels come from A's pair metadata (`sentence_id`, `speaker`,
`style`, `room_id`); probes train jointly with the model and are saved in checkpoints.
`batch_size` in `configs/train.yaml` is the number of pairs per optimizer step.

Optimiser: AdamW (lr 3e-4, weight decay 0.01), 500-step linear warmup then cosine
decay, gradient clipping at 1.0. The encoder stays frozen; only the heads, decoder and
probes are updated. Gradient reversal is a custom `torch.autograd.Function`
(`losses.gradient_reverse`): identity forward, negated gradient backward.

## Running

```bash
cd awaaz
pip install -r requirements/train.txt
python -m src.train --config configs/train.yaml --run-name final
python -m src.train --config configs/train.yaml --run-name final --resume
```

Checkpoints store only the trained heads and decoder, not WavLM. `model.load_weights(path)`
loads them into a model, and `model.encode` / `decode` (used by the app and eval) load
automatically from `AWAZ_CHECKPOINT` or `checkpoint:` in `configs/app.yaml`
(`ckpt/latest.pt`).

For a quick smoke test: `--epochs 1 --max-steps 5 --device cpu`. `--epochs` and
`--max-steps` override the config, and `--device` selects `cuda`, `mps` or `cpu`.
Training exits with a clear message if A's prepared data (`data/processed/`) is
missing. Each run writes `ckpt/<run-name>/last.pt`, `best.pt` and `log.jsonl`; the
layout and the run names are in [`ckpt/README.md`](../../ckpt/README.md).

## What is verified, and what is not

`tests/test_model.py` covers the code shapes, tokenizer, greedy decoder, CTC, pair
consistency, code swaps, the gradient reversal sign, the weight ramp, adversarial
probes, cross-covariance, checkpoint saving/loading, and one full `run_epoch` optimizer
step on two synthetic pairs using the real `audio.mel`, a tiny randomly initialised
WavLM and batches of two pairs.

No real training run has happened yet: A's SynSpeech archive (~11.5 GB of audio) is
not available locally and no GPU has been used for training. Real metrics will be
added to A's results table after a full run; nothing here is tuned to results yet.

## Limits

- Content is frame-aligned and the decoder reads timing from it, so speaking rate can
  still leak style cues.
- The WavLM encoder is frozen to fit the compute budget; fine-tuning is left as future
  work.
- Room is a 64-dim vector and is evaluated through RT60, a coarse summary of acoustics.
