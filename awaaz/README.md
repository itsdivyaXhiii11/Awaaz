# Awaaz

**Split any voice into words, speaker, style and room.**

Awaaz takes a 16 kHz speech clip and separates it into four independent codes — **content** (what is said), **speaker** (who says it), **style** (how it is said) and **room** (where it was recorded). Change one code and rebuild the audio: the same words in another voice, the same clip in a bigger room, and so on.

Built for **SIC AI Hackathon 4, Problem 3 (Speech Disentanglement)**.

**Project materials:** [written report (PDF)](docs/report/Awaaz_Project_Report.pdf) · [editable report (DOCX)](docs/report/Awaaz_Project_Report.docx) · [presentation deck](docs/presentation.pptx)

> **Project status:** all core modules are implemented and covered by synthetic interface tests. The app and web UI call B's real `encode`/`decode` and A's room presets. Data preparation passed on Colab and the `v1` and `final` runs are trained on a Colab T4 GPU; `baseline` training, evaluation numbers, checkpoint links and the demo video are still pending — see [Results](#results).

## Demo

The Gradio app (`app.py`) has four tabs:

| Tab | What it does |
|---|---|
| Analyse | Transcript decoded from the content head (greedy CTC) plus acoustic estimates of voice, style and RT60 and the spectrogram |
| Swap Lab | Takes speaker, style, room or content from clip B and puts it into clip A; `alpha` linearly blends continuous codes (content switches at `alpha >= 0.5`) |
| Room Changer | Re-records a clip with the held-out RIR for the `small room`, `classroom` or `hall` preset from `data/processed/room_presets.json` |
| Results | Reads `results/<run>_report.json` (leakage matrix, EER, audio quality) and `results/comparison_summary.md`; shows a message until evaluation artifacts exist |

Without a trained checkpoint the app still starts with randomly initialised heads and shows a warning in Analyse. Room Changer needs the prepared data (the preset JSON and RIR wavs under `data/`). Gender, style and RT60 in Analyse are acoustic estimates (pitch, voicing, envelope decay) until trained probe classifiers are exported; the transcript and the swap/room audio come from the real model and RIR paths.

### Web UI

The nine static pages in `ui/` are served by a zero-dependency Python backend with a JSON API:

```bash
python web_app.py            # http://127.0.0.1:7861/
python web_app.py --port 8000
```

`ui/awaaz-api.js` progressively wires Analyse, Swap Lab, Room Changer and Results to `/api/analyse`, `/api/swap`, `/api/room` and `/api/results`. See [examples/README.md](examples/README.md) for command-line and curl/Python API recipes.

## How it works

```
audio -> frozen WavLM -> four heads -> mel decoder -> pretrained HiFi-GAN -> audio
                          |  content (CTC characters)
                          |  speaker (vector)
                          |  style   (vector)
                          |  room    (vector)
```

| Code | Shape | Head |
|---|---|---|
| Content | `(T,)` character ids | Linear layer over WavLM frames, CTC loss |
| Speaker | `(192,)` vector | Attentive pooling |
| Style | `(64,)` vector | Attentive pooling |
| Room | `(64,)` vector | Attentive pooling |

Training uses single-factor pairs from the data pipeline plus three objectives: mel reconstruction (L1), CTC on content, pair consistency on shared factors, adversarial probes with gradient reversal (12 small MLPs) and a cross-covariance penalty between codes. The adversarial and cross-covariance weights ramp in over 2000 steps. Full details are in [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

## Data

Two public datasets are used (never committed to git):

| Dataset | Role | Licence |
|---|---|---|
| [SynSpeech Medium](https://zenodo.org/records/14050653) | Speech: 25 speakers (15 F, 10 M), 452 unique sentences, 4 styles, 16 kHz | CC BY 4.0 |
| [RIR-Mega](https://huggingface.co/datasets/mandipgoswami/rirmega) (`rir_output_1k`) | 1,000 synthetic room impulse responses with RT60 metadata | CC BY-NC 4.0 (non-commercial) |

Disjoint splits are enforced with `verify_splits()` and `verify_pairs()` (5 held-out speakers, 50 held-out sentences, 20% held-out rooms; verified counts: `train` 29,880 · `val` 216 · `test` 1,160 · `speaker_probe` 4,176). See [data/README.md](data/README.md) for download steps, the processed CSV schema and verified room presets.

## Evaluation

Implemented in `src/probes.py` and `src/eval.py`:

- **Content:** WER and CER
- **Speaker:** cosine-similarity EER on held-out speakers
- **Style & gender:** accuracy and Macro-F1
- **Room:** RT60 MAE, RMSE, max error and Pearson *r*
- **Leakage matrix:** linear probe for every factor on every code
- **Swaps:** target factor moves toward donor B while non-target factors stay anchored to A
- **Audio quality:** STOI, PESQ and a blind listening-test template (`results/listening_test_template.csv`)

Success criterion: each code predicts its own factor best (diagonal dominates every row). Stretch target: off-diagonal leakage within 10 percentage points of chance.

## Getting started

Requires Python 3.10 or newer. Run commands from the `awaaz/` directory.

```bash
python -m venv .venv
source .venv/bin/activate
```

| Task | Command |
|---|---|
| App / demo | `pip install -r requirements/app.txt` |
| Training (GPU recommended) | `pip install -r requirements/train.txt` |
| Evaluation | `pip install -r requirements/eval.txt` |
| Tests | `pip install pytest` |

Two pretrained models download automatically on first use (never stored in git): WavLM (`microsoft/wavlm-base-plus`, ~380 MB) and the HiFi-GAN vocoder (`speechbrain/tts-hifigan-libritts-16kHz`, ~50 MB).

### Run the app

```bash
python app.py
```

Gradio serves the UI at `http://127.0.0.1:7860` by default.

### Model checkpoint

`src.model.encode` / `decode` load trained heads automatically from, in order:

1. the `AWAZ_CHECKPOINT` environment variable;
2. the `checkpoint:` entry in `configs/app.yaml` (default `ckpt/latest.pt`).

Checkpoints store only the trained heads and decoder (a few MB), not WavLM. Without a checkpoint the app runs with randomly initialised heads.

### Data preparation

Download SynSpeech Medium and RIR-Mega into `data/raw/` (see [data/README.md](data/README.md)), then:

```bash
python -m src.data --config configs/data.yaml --mode prepare
python -m src.data --config configs/data.yaml --mode verify
```

### Training

```bash
python -m src.train --config configs/train_baseline.yaml --run-name baseline   # CTC + mel only
python -m src.train --config configs/train_v1.yaml --run-name v1               # + pair consistency
python -m src.train --config configs/train_final.yaml --run-name final         # + GRL + cross-covariance
# continue after a Colab disconnect:
python -m src.train --config configs/train_final.yaml --run-name final --resume
```

`configs/train.yaml` holds the defaults and is identical in values to `train_final.yaml`. Smoke test: `--epochs 1 --max-steps 5 --device cpu`. Checkpoints go to `ckpt/<run-name>/{last.pt,best.pt,log.jsonl}`; see [ckpt/README.md](ckpt/README.md) for the run layout.

### Evaluation

```bash
for run in baseline v1 final; do
  AWAZ_CHECKPOINT=ckpt/$run/best.pt \
    python -m src.eval --config configs/data.yaml --mode eval --prefix $run --split test
done
python -m src.eval --config configs/data.yaml --mode compare \
  --baseline results/baseline_report.json --candidate results/final_report.json
```

### Tests

```bash
pytest -q
```

The tests cover code shapes, tokenizer, CTC, pair consistency, code swaps, gradient reversal, adversarial probes, cross-covariance, checkpoint save/load, data splits and pair verification, audio round-trip, and file ownership against `.github/CODEOWNERS`.

## Repository layout

```
app.py            Gradio app (Analyse, Swap Lab, Room Changer, Results)
web_app.py        stdlib HTTP server for the web UI and JSON API
ui/               nine static web UI pages plus awaaz-api.js live wiring
examples/         command-line and API usage recipes
src/              data, model, losses, training, evaluation, probes, audio and inference modules
configs/          settings for data, training and the app
requirements/     packages for the app, training and evaluation
data/             dataset notes (raw/processed data is not stored in git)
ckpt/             checkpoint layout and run notes (weights are not stored in git)
results/          evaluation outputs and listening-test template
tests/            interface, unit and ownership tests
docs/             architecture, report/, presentation.pptx, README parts and slide notes
```

File ownership and team working rules are in [OWNERS.md](OWNERS.md) and [CONTRIBUTING.md](CONTRIBUTING.md).

## Results

Evaluation has **not** been run on the held-out test split yet, so no numbers are reported here. Data was prepared on Colab (`src.data --mode prepare/verify`, counts 29,880 train / 216 val / 1,160 test / 4,176 speaker_probe) and the `v1` and `final` runs are trained on a Colab T4 GPU. Nothing in the results tables is estimated or hand-edited.

| Run | Config | Status |
|---|---|---|
| Entangled baseline | mel + CTC only (`train_baseline.yaml`) | training pending |
| Awaaz v1 | + four heads + pair consistency (`train_v1.yaml`) | trained on Colab T4; evaluation and checkpoint link pending |
| Awaaz final | + gradient reversal + cross-covariance (`train_final.yaml`) | trained on Colab T4; evaluation and checkpoint link pending |

Metrics, probe matrices, heatmaps and baseline comparisons will be added here under `results/` once `baseline` finishes and `src.eval` runs on the test split. See [results/README.md](results/README.md) for the expected artifacts. The architecture and hands-on implementation deck is [`docs/presentation.pptx`](docs/presentation.pptx); slide text and speaker notes are under [`docs/slides/`](docs/slides/).

## Limitations

- The content code is frame-aligned, so speaking rate / timing can still carry style cues.
- SynSpeech Medium has 25 synthetic speakers, so real-speaker generalisation is limited.
- RIR-Mega rooms are simulated rather than recorded.
- The WavLM encoder is frozen to fit the compute budget; fine-tuning is left as future work.
- The room code is a 64-dim vector evaluated through RT60, a coarse summary of room acoustics.
- Analyse's gender/style/RT60 values are acoustic estimates (autocorrelation F0, voicing/F0 variation, envelope decay), not trained classifiers; the evaluation probes measure how separable the codes are.

## Team

- **Divyanshi Singh**
- **Jhanvi Rani**
- **Srishti Bharti**

## Contributing

Contributions follow the file ownership rules in [OWNERS.md](OWNERS.md) and the workflow in [CONTRIBUTING.md](CONTRIBUTING.md). Please run `pytest` before opening a pull request. Do not commit datasets, weights or API keys.

## License

Code is released under the [MIT License](LICENSE). The datasets and pretrained models keep their own licences.

## Acknowledgements

SynSpeech, RIR-Mega, WavLM, HiFi-GAN and SpeechBrain.
