# Member A Video Script — Results and Limits (40 s)
<!-- Owner: A -->

**Target duration:** ~40 seconds (~95–105 words at natural speaking pace)

**[0:00–0:15] Show: `baseline_probe_heatmap.png` side-by-side with `final_probe_heatmap.png`**
> "To test whether Awaaz truly separates the four factors, we trained a linear probe for every factor on every code, and compared our final model against an entangled baseline. On the baseline, leakage spreads across all codes. On our model, [INSERT REAL RESULT: diagonal dominance / off-diagonal drop from `results/comparison_summary.md`]."

**[0:15–0:28] Show: Metrics table (WER, EER, Style Macro-F1, RT60 MAE, STOI/PESQ)**
> "On held-out speakers, sentences and rooms, we report WER and CER, speaker EER, style macro-F1, RT60 error, and STOI/PESQ — plus swap checks confirming that changing one factor preserves the others."

**[0:28–0:40] Show: Slide 8 — Known Limits**
> "Three honest limits remain: frame-aligned content can still carry speaking-rate cues for style, SynSpeech uses 25 synthetic speakers, and RIR-Mega rooms are simulated. Real-room and natural-emotion benchmarks are our next step."
