# Member A Slides Content (Slides 4, 7, 8)
<!-- Owner: A — drop into C's slide template when joining on Dec 31 -->

## Slide 4 — Data and Pairs

**Title:** Data & Single-Factor Pairs

**Bullet points:**
- **Speech:** SynSpeech Medium (CC BY 4.0) — 25 speakers (15 F, 10 M), 452 unique normalized sentences (100% shared across all speakers), 4 styles (`default`, `friendly`, `sad`, `whispering`), 16 kHz.
- **Rooms:** RIR-Mega `rir_output_1k` (CC BY-NC 4.0) — 1,000 synthetic RIR `.wav` files with RT60 metadata.
- **Disjoint splits (`seed: 0`):** 5 speakers, 50 sentences and 200 rooms held out (`train`: 29,880 · `val`: 216 · `test`: 1,160 · `speaker_probe`: 4,176). Zero overlap enforced by `verify_splits()`, including duplicate-sentence grouping by `sentence_id`.
- **Single-factor pairs:**
  - `speaker` pair: same sentence, style, room · different speaker
  - `style` pair: same speaker, sentence, room · different style
  - `room` pair: same speaker, sentence, style · different RIR
  - `content` pair: same speaker, style, room · different sentence
- **Room presets:** `small_room`, `classroom`, `hall` selected strictly from held-out test rooms.

**Visual:** 2×2 table of the four pair types + split overlap diagram (train / val / test / speaker_probe).

---

## Slide 7 — Results

**Title:** Probe Matrix & Baseline Comparison

**Status note:** Populate directly from `results/` after running `src/eval.py` on Member B's frozen checkpoint. Do not estimate or hand-edit numbers.

**Artifacts to embed:**
- `results/baseline_probe_heatmap.png` (Entangled baseline)
- `results/final_probe_heatmap.png` (Awaaz final checkpoint)
- `results/comparison_summary.md` (Delta matrix: candidate − baseline)

**Metrics table:**
| Metric | Entangled Baseline | Awaaz Final | Target |
|---|---|---|---|
| WER / CER | `TBD` | `TBD` | <= +5 pts on swap |
| Speaker EER (held-out) | `TBD` | `TBD` | Lower is better |
| Style Macro-F1 | `TBD` | `TBD` | Higher is better |
| RT60 MAE (s) | `TBD` | `TBD` | Lower is better |
| STOI / PESQ | `TBD` | `TBD` | Higher is better |
| Mean off-diag leakage | `TBD` | `TBD` | Lower than baseline |

**Key check:** Does each code predict its own factor best? Are off-diagonal cells within 10 points of chance?

---

## Slide 8 — Limits

**Title:** Known Limitations & Honest Gaps

**Bullet points:**
- **Frame timing leaks style:** CTC content codes remain aligned to time, so speaking rate and pauses can still carry style information.
- **Synthetic speech:** SynSpeech Medium covers 25 synthetic speakers across 4 prompted styles; generalisation to real, expressive speech is not yet tested.
- **Simulated rooms:** RIR-Mega contains synthetic impulse responses; real-room tests (dEchorate, VOiCES) are out of scope for Round 2.
- **Non-commercial RIR licence:** RIR-Mega is CC BY-NC 4.0.
- **Honest reporting:** Full probe matrix is reported including weak cells and swap failures, plus a small blind listening test.
