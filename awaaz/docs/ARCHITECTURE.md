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
| Gradient reversal + cross-covariance | TBD | disentanglement |

Pair consistency (`losses.pair_consistency_loss`) averages the L1 distance between the
codes of the factors a pair shares (A's `labels["same"]`): speaker, style and room
vectors directly, content on the frame logits trimmed to the shorter sequence.
`model.swap_codes(codes_a, codes_b, factor)` builds the swapped four-code dict that
`decode()` consumes.

The content head is trained with CTC on the transcript from A's pair labels:
`model.text_to_ids(text)` produces the target ids and `model.greedy_decode(logits)`
turns frame logits back into ids, which `model.ids_to_text()` maps to a transcript.
Training stops early with a clear message if A's prepared data or C's `mel()` is missing.

## Evaluation

Add the metrics and probe design here.
