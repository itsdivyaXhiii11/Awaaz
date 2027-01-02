# Data, evaluation and results (Owner: A)

## Data

Awaaz uses two public datasets (never committed to git; see [`data/README.md`](../../data/README.md) for download steps):

| Dataset | Role | Details | Licence |
|---|---|---|---|
| [SynSpeech Medium](https://zenodo.org/records/14050653) | Speech (content, speaker, gender, style) | 25 synthetic speakers (15 F, 10 M), 452 unique normalized shared sentences (453 raw, 50,000 clips), 4 styles (`default`, `friendly`, `sad`, `whispering`), 16 kHz | CC BY 4.0 |
| [RIR-Mega](https://huggingface.co/datasets/mandipgoswami/rirmega) | Room acoustics (RIRs, RT60) | `data/audio/rir_output_1k`: 1,000 synthetic RIR `.wav` files with room families and RT60 metadata | CC BY-NC 4.0 (non-commercial) |

### Disjoint splits

Splits are created by `src/data.py` with fixed seed (`configs/data.yaml`, `seed: 0`):
- **Speakers:** 5 held out for `test` (2 for `val`, remainder for `train`).
- **Sentences:** 50 held out for `test` (25 for `val`, remainder for `train`).
- **Rooms:** 20% held out for `test` (10% for `val`, remainder for `train`).
- **Zero-leakage guarantee:** `verify_splits()` asserts that no held-out speaker, sentence or room appears in `train`, and that every `test` clip uses only held-out speakers, sentences and rooms.
- **Speaker leakage probe set (`speaker_probe`):** known (`train`) speakers reading held-out (`test`) sentences, used specifically to test speaker leakage in non-speaker codes.
- **Room presets:** `small_room`, `classroom` and `hall` are drawn exclusively from held-out `test` rooms.

### Single-factor training pairs (`get_pairs(split, kind)`)

| Pair kind | Kept the same | Differs |
|---|---|---|
| `speaker` | sentence, style, room | speaker |
| `style` | speaker, sentence, room | style |
| `room` | speaker, sentence, style | room (FFT convolution, direct-path aligned) |
| `content` | speaker, style, room | sentence |

Every pair is checked by `verify_pairs()` so only the target factor differs.

## Evaluation

All metrics and probes are implemented in `src/probes.py` and `src/eval.py`:

| Check | Metric / method |
|---|---|
| Content | WER and CER (`jiwer` with Levenshtein fallback) |
| Speaker | Cosine-similarity EER on held-out speakers |
| Style & gender | Accuracy and Macro-F1 |
| Room | RT60 MAE, RMSE, max error and Pearson *r* |
| Leakage matrix | Linear probe for every factor (`content`, `speaker`, `style`, `room`) on every code; speaker leakage uses held-out sentence groups (`GroupKFold`) |
| Swaps | Target factor moves toward donor B; non-target factors stay anchored to A; WER increase <= 5 percentage points |
| Audio quality | STOI (`pystoi`), PESQ (`pesq`), plus blind listening test (`results/listening_test_template.csv`) |

**Success criterion:** each code predicts its own factor best (diagonal dominates every row).
**Stretch target:** every off-diagonal cell is within 10 percentage points of chance.

## Results

> **Evaluation pending the final training run.**
> Evaluation scripts (`src/probes.py`, `src/eval.py`) and unit tests are complete, and data preparation passed on Colab (`python -m src.data --mode prepare/verify`: 29,880 train / 216 val / 1,160 test / 4,176 `speaker_probe` clips). `v1` and `final` are trained on a Colab T4 GPU; `baseline` is the remaining run. Real numbers are intentionally **not** populated until evaluation runs on the test split with the trained checkpoints (kept on Drive until uploaded), so nothing here is estimated or hand-edited.
>
> Once the checkpoints are available, run (on Colab or locally):
> ```bash
> cd awaaz
> python -m src.data --config configs/data.yaml --mode prepare
> python -m src.data --config configs/data.yaml --mode verify
> for run in baseline v1 final; do
>   AWAZ_CHECKPOINT=ckpt/$run/best.pt \
>     python -m src.eval --config configs/data.yaml --mode eval --prefix $run --split test
> done
> python -m src.eval --config configs/data.yaml --mode compare --baseline results/baseline_report.json --candidate results/final_report.json
> ```

| Model | WER ↓ | CER ↓ | Speaker EER ↓ | Style Macro-F1 ↑ | RT60 MAE (s) ↓ | STOI ↑ | PESQ ↑ | Diagonal wins? |
|---|---|---|---|---|---|---|---|---|
| Entangled baseline | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD |
| Awaaz v1 (4 heads + pair) | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD |
| Awaaz final (+ GRL + cov) | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD |

## Known limits

- Content tokens are frame-aligned, so speaking rate / timing can still carry style cues.
- SynSpeech Medium has 25 synthetic speakers (generated with OpenVoice); real-world speaker diversity is limited.
- RIR-Mega rooms are simulated rather than recorded (real-room evaluation on dEchorate/VOiCES is deferred to future work).
- Real evaluation metrics, including any failures or remaining leakage, will be reported honestly without cherry-picking.
