# Final demo video (Owner: C)

**Video link:** _pending recording — add the YouTube / Drive link here once the demo is recorded._

## What the recording should cover

1. **Setup (10 s):** `python app.py` opens the Gradio app at `http://127.0.0.1:7860` with a trained checkpoint at `ckpt/latest.pt` (or `AWAZ_CHECKPOINT` set).
2. **Analyse (10 s):** upload a short clip; show transcript, gender/style estimates, RT60 and the spectrogram.
3. **Swap Lab (10 s):** upload clip A and clip B; swap speaker (and room) with `alpha` between 0 and 1; play the rebuilt audio.
4. **Room Changer (5 s):** apply the `hall` preset to a dry clip and play the result.
5. **Results (5 s):** show the leakage matrix loaded from `results/final_report.json`.
6. **Web UI (5 s):** open `http://127.0.0.1:7861/` and show the Analyse page calling the same backend.

## Script

The spoken walkthrough is in [`video/C/script.md`](video/C/script.md). Slide text is in [`slides/C/slides_1_2_3_7_8_9_11_12_14.md`](slides/C/slides_1_2_3_7_8_9_11_12_14.md).
