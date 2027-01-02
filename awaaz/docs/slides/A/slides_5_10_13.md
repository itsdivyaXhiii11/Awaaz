# Member A Slide Notes (Slides 5, 10, 13)
<!-- Owner: A. Final deck: docs/presentation.pptx (rebuild with docs/slides/C/build_presentation.py). -->

## Slide 5 — Data and Single-Factor Pairs

**Title:** Single-factor pairs make disentanglement learnable

- **Speech:** SynSpeech Medium (CC BY 4.0) — 25 synthetic speakers (15 F, 10 M), 452 unique normalized sentences, 4 styles (`default`, `friendly`, `sad`, `whispering`), 16 kHz.
- **Rooms:** RIR-Mega `rir_output_1k` (CC BY-NC 4.0) — 1,000 synthetic RIR `.wav` files with RT60 metadata.
- **Disjoint splits (`seed: 0`):** 5 speakers, 50 sentences and 200 rooms held out — `train` 29,880 clips · `val` 216 · `test` 1,160 · `speaker_probe` 4,176. `verify_splits()` enforces zero overlap, including duplicate-sentence grouping by `sentence_id`.
- **Single-factor pairs (`get_pairs(split, kind)`):**
  - `content`: same speaker, style, room · different sentence
  - `speaker`: same sentence, style, room · different speaker
  - `style`: same speaker, sentence, room · different style
  - `room`: same speaker, sentence, style · different RIR
- **Pair caps:** 1,000 train / 200 val per kind.
- **Room presets:** `small_room`, `classroom`, `hall` come strictly from held-out test rooms.
- **Status:** data preparation verified on Colab; raw/processed files stay on Drive and are never committed.

## Slide 10 — Evaluation and Probes

**Title:** Measure leakage, not just reconstruction

- **Metrics (`src.eval`):** content WER/CER, speaker EER on held-out codes, style Macro-F1, RT60 MAE, STOI/PESQ, and linear probe leakage matrix.
- **Probe matrix:** train one linear probe per factor (`content`, `speaker`, `style`, `room`) and score every code with every probe. Diagonal should dominate; off-diagonal cells near chance mean low leakage.
- **Commands:**
  - `AWAZ_CHECKPOINT=ckpt/final/best.pt python -m src.eval --config configs/data.yaml --mode eval --prefix final --split test`
  - `python -m src.eval --config configs/data.yaml --mode compare --baseline results/baseline_report.json --candidate results/final_report.json`
- **Artifacts:** `results/<run>_report.json`, `<run>_probe_heatmap.png`, `comparison_summary.md/.json`, listening-test template and WAV samples.
- **Honest status:** `v1` and `final` are trained on a Colab T4; `baseline` and the test-split evaluation are pending. Results tables stay `TBD` until real files exist in `results/`; the app never fabricates numbers.

## Slide 13 — Limitations and Roadmap (A contribution)

**Title:** Known limits and next engineering steps

- **Frame-aligned content:** CTC codes remain aligned to time, so speaking rate and pauses can still carry style information. Next: richer temporal pooling, style-invariant augmentation and probe checks.
- **Synthetic speech and rooms:** SynSpeech Medium covers 25 synthetic speakers and RIR-Mega rooms are simulated; real speech/room generalisation is untested. Next: validate on real speech and additional RIR datasets within licence terms.
- **Acoustic estimates in Analyse:** gender/style/RT60 currently use pitch, voicing and envelope heuristics. Next: save trained probe classifiers in evaluation and load them in `src/infer.py`.
- **Data licensing:** RIR-Mega is CC BY-NC 4.0; datasets and weights are not committed.
- **Roadmap:** finish `baseline` → evaluate test split for all runs → publish checkpoints → populate Results tables/heatmaps/UI from real files → harden deployment with pre-cached weights and bundled RIR presets.
