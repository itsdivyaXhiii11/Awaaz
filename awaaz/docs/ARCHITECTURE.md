# Architecture
<!-- Owner: B -->

## Pipeline

```mermaid
flowchart LR
  A[Audio 16 kHz] --> W[Frozen WavLM]
  W --> C[Content head, CTC]
  W --> S[Speaker head]
  W --> T[Style head]
  W --> R[Room head]
  C --> D[Mel decoder]
  S --> D
  T --> D
  R --> D
  D --> V[Pretrained HiFi-GAN]
  V --> O[Audio out]
```

## Codes

`encode(wav)` takes a 16 kHz mono waveform of shape `(N,)` or `(1, N)`, `N <= 160000`,
and returns four discrete codes. `decode(codes)` takes that dict back and returns a mel.

| Code | Shape | Type | Head |
|---|---|---|---|
| `content` | `(T,)` | `int64`, ids into `CONTENT_VOCAB` (0 = CTC blank) | Linear layer over WavLM frames, CTC loss |
| `speaker` | `(192,)` | `float32` | Attentive pooling |
| `style` | `(64,)` | `float32` | Attentive pooling |
| `room` | `(64,)` | `float32` | Attentive pooling |

`T = floor((N - 400) / 320) + 1` is WavLM's frame count (50 frames/second).
The mel returned by `decode` has shape `(80, ceil(T * 320 / 256))` at 16 kHz, hop 256:
the vocoder's settings (`speechbrain/tts-hifigan-libritts-16kHz`). It is 1-2 frames
shorter than `src.audio.mel(wav)` because WavLM drops the first 400 samples; training
aligns the target to the decoder length.

Sizes, vocab and mel settings live in `configs/train.yaml`. `src/model.py` reads
`N_MELS`, `HOP_LENGTH`, `WIN_LENGTH` and `N_FFT` from `src/audio.py` when C adds them,
and falls back to the same values until then.

## Training

```bash
python -m src.train --config configs/train.yaml --run-name baseline
```

Reads `configs/train.yaml`, takes clips from A's `get_pairs(split, kind)`, and writes
`ckpt/<run-name>/last.pt`, `best.pt` (lowest validation loss) and `log.jsonl`.
`--resume` continues from `last.pt`; `--epochs` and `--max-steps` override the config
for smoke tests.

The baseline objective is mel L1 (`losses.mel_l1_loss`) between `decode(encode(wav))`
and C's `audio.mel(wav)`, trimmed to the shorter of the two. Optimiser is AdamW with
linear warmup then cosine decay, gradient clipping from `grad_clip`, and the encoder
stays frozen and in eval mode.

| Term | Weight | Added in |
|---|---|---|
| Mel L1 | 1.0 | baseline |
| CTC (`ctc_weight`) | 0.5 | content head |
| Pair consistency (`consistency_weight`) | 0.5 | four heads |
| Adversarial probes (`adv_weight`, `ramp_steps`) | 0.05 | disentanglement |
| Cross-covariance (`cross_cov_weight`, `ramp_steps`) | 0.05 | disentanglement |

Pair consistency (`losses.pair_consistency_loss`) averages the L1 distance between the
codes of the factors a pair shares (A's `labels["same"]`): speaker, style and room
vectors directly, content on the frame logits trimmed to the shorter sequence.
`model.swap_codes(codes_a, codes_b, factor)` builds the swapped four-code dict that
`decode()` consumes.

Disentanglement has two terms, both ramped linearly from 0 to their weight over
`ramp_steps` optimizer steps (`losses.ramp_weight`):

- Adversarial probes (`losses.AdversarialProbes`): one small MLP `CodeProbe` for each
  ordered (code, factor) pair where the factor is not the code itself (12 probes), e.g.
  speaker probe reading the content code. Each probe reads its code through
  `losses.gradient_reverse`, so the probe learns to predict the factor normally while
  the code receives the negated gradient and learns to hide it. Probe class labels come
  from the training split's pair metadata (`sentence_id` for content, `speaker`,
  `style`, `room_id`), mapped to indices by `train.build_vocabs`. Probes are saved in
  the checkpoint under `"probes"` and optimised with the model. The content code probed
  is the mean of its frame logits over time.
- Cross-covariance (`losses.cross_covariance_loss`): each code in the batch is
  standardised across clips, then the mean squared entry of the cross-covariance
  between every pair of codes is penalised.

One optimizer step consumes `batch_size` pairs in `configs/train.yaml`; the two
batch-level terms read the codes of all clips in that batch.

The content head is trained with CTC on the transcript from A's pair labels:
`model.text_to_ids(text)` produces the target ids and `model.greedy_decode(logits)`
turns frame logits back into ids, which `model.ids_to_text()` maps to a transcript.
Training stops early with a clear message if A's prepared data or C's `mel()` is missing.

Checkpoints (`ckpt/<run-name>/last.pt` and `best.pt`) hold `model` (heads and decoder,
written by `model.trainable_state()`), `probes`, `optimizer`, `scheduler`, `epoch`,
`step`, `best_val`, `config` and `run`. The frozen WavLM encoder is not stored; it is
rebuilt from `encoder` in the config. `model.load_weights(path)` loads a checkpoint
into a model, and `model.get_model()` (used by `encode` and `decode`) picks the
checkpoint from `AWAZ_CHECKPOINT` first, then `checkpoint` in `configs/app.yaml`
(`ckpt/latest.pt`), leaving random heads when no file exists. See
[`ckpt/README.md`](../ckpt/README.md) for the run names and layout.

## Evaluation

A's `src/probes.py` and `src/eval.py` read this module through the same interface the
app uses: `model.encode(wav, return_logits=True)` for the four codes and content
logits, `model.decode(codes)` for reconstructions, `model.greedy_decode(logits)` and
`model.ids_to_text` for transcripts, and `model.swap_codes(a, b, factor)` followed by
`decode` (and C's `vocode`) for swap tests. Metrics, leakage matrices and the results
table live in [`docs/readme_parts/A_data_results.md`](readme_parts/A_data_results.md).
