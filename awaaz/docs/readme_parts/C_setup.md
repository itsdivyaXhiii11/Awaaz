# Setup and how to run (Owner: C)

Member C's part is the audio layer (`src/audio.py`), the inference helpers
(`src/infer.py`), the four-tab Gradio app (`app.py`) and the app settings
(`configs/app.yaml`). Owners A (data/eval) and B (model/training) are described in
[`A_data_results.md`](A_data_results.md) and [`B_model.md`](B_model.md).

## 1. Install

Python 3.10 or newer. From the `awaaz/` directory:

| Task | Command |
|---|---|
| App / demo | `pip install -r requirements/app.txt` |
| Training (GPU recommended) | `pip install -r requirements/train.txt` |
| Evaluation | `pip install -r requirements/eval.txt` |
| Tests | `pip install pytest` |

Two pretrained models are downloaded on first use, never stored in git: WavLM
(`microsoft/wavlm-base-plus`, ~380 MB) when the model is built, and the HiFi-GAN
vocoder (`speechbrain/tts-hifigan-libritts-16kHz`, ~50 MB) on the first `vocode()`
call (into `pretrained_models/`).

## 2. Data, training and evaluation (owners A and B)

```bash
# raw SynSpeech archive + RIR-Mega in data/raw/ (see data/README.md), then:
python -m src.data --config configs/data.yaml --mode prepare
python -m src.data --config configs/data.yaml --mode verify

python -m src.train --config configs/train_baseline.yaml --run-name baseline --device cuda
python -m src.train --config configs/train_v1.yaml --run-name v1 --device cuda
python -m src.train --config configs/train_final.yaml --run-name final --device cuda
# after a Colab disconnect, continue from last.pt:
python -m src.train --config configs/train_final.yaml --run-name final --resume

for run in baseline v1 final; do
  AWAZ_CHECKPOINT=ckpt/$run/best.pt \
    python -m src.eval --config configs/data.yaml --mode eval --prefix $run --split test
done
```

Current training status: data preparation passed on Colab and `v1` and `final` are trained on a T4 GPU; `baseline` is still to run, then evaluation on the test split writes `results/<run>_report.json`.

Checkpoints go to `ckpt/<run-name>/{last.pt,best.pt,log.jsonl}` (see
[`ckpt/README.md`](../../ckpt/README.md)); model and loss details are in
[`docs/ARCHITECTURE.md`](../ARCHITECTURE.md).

Training needs a GPU runtime (on Colab: Runtime -> Change runtime type -> T4 GPU,
then check `torch.cuda.is_available()`). `max_pairs_per_kind` in
`configs/train.yaml` caps how many pairs are held in RAM; the default 1,000 train
pairs per kind (4,000 pairs, ~4-5 GB) fits a free Colab GPU. For long Colab runs,
point `ckpt_dir` at Google Drive and use `--resume` after a disconnect.

## 3. Plug in a trained checkpoint

`src.model.encode` / `decode` (used by the app and by `src/eval.py`) build the model
once and load the trained heads automatically from, in order:

1. the `AWAZ_CHECKPOINT` environment variable, e.g.
   `export AWAZ_CHECKPOINT=ckpt/final/best.pt`;
2. the `checkpoint:` entry in `configs/app.yaml` (default `ckpt/latest.pt`), resolved
   relative to `awaaz/`.

So either copy the best checkpoint into place or export the variable:

```bash
cp ckpt/final/best.pt ckpt/latest.pt
```

Checkpoints contain only the heads and decoder (a few MB), not WavLM. Without a
checkpoint the app still starts with randomly initialised heads and the Analyse tab
shows a warning; its transcript and swapped audio then come from untrained heads.

## 4. Run the app

```bash
python app.py
```

Gradio serves the UI at `http://127.0.0.1:7860` by default; call
`demo.launch(share=True)` for a public demo link.

| Tab | What it does |
|---|---|
| Analyse | Transcript decoded from the content head (greedy CTC), acoustic estimates of gender, style and RT60, and the log-mel spectrogram |
| Swap Lab | Takes speaker, style, room or content from clip B and puts it into clip A; `alpha` blends the donor code |
| Room Changer | Re-records a clip with the held-out RIR for a `small room`, `classroom` or `hall` preset (needs `data/processed/room_presets.json` and the RIR wavs) |
| Results | Leakage matrix, EER, audio quality and comparison summary read from `results/` |

### Web UI and API

The static pages in `ui/` are served by `web_app.py` (Python standard library only, no extra dependencies):

```bash
python web_app.py                      # http://127.0.0.1:7861/
python web_app.py --host 0.0.0.0 --port 7861
```

Endpoints (JSON, base64 audio, 25 MB body limit):

| Method | Path | Body / result |
|---|---|---|
| GET | `/api/health` | status, checkpoint info, room presets |
| GET | `/api/results` | runs, reports and comparison from `results/` |
| GET | `/api/presets` | room preset names |
| POST | `/api/analyse` | `audio_b64`, `filename` -> transcript, gender, style, rt60_sec, warning |
| POST | `/api/swap` | `audio_a_b64`, `audio_b_b64`, `factor`, `alpha` -> WAV base64 |
| POST | `/api/room` | `audio_b64`, `preset` -> WAV base64 and preset details |

`ui/awaaz-api.js` adds live calls to Analyse, Swap Lab, Room Changer and Results while the pages keep working as mockups without the backend. `examples/analyse_clip.py` exposes the same paths from the command line; see [examples/README.md](../../examples/README.md).

## 5. Tests

```bash
pytest -q
```

Expected: all tests pass. The ownership tests check that every file is covered by
`.github/CODEOWNERS`.

## 6. Current status of the app

All four tabs, the web UI/API and the audio round-trip are wired to real code paths today: `analyse()` decodes the transcript from the model's content head and computes acoustic estimates for gender, style and RT60; `swap()` blends continuous speaker/style/room codes with `alpha` and switches content tokens at `alpha >= 0.5`; `change_room()` convolves with the preset's RIR from `data/processed/room_presets.json`; Results reads `results/<run>_report.json` and `results/comparison_summary.*`. Every path is covered by tests with synthetic inputs.

Still pending (blocked on the final runs/evaluation): `baseline` training, real evaluation numbers and listening tests in `results/`, checkpoint links/`ckpt/latest.pt`, verifying the app with a trained checkpoint, and recording the final demo video (`docs/demo-video.md` holds the script and checklist). `v1` and `final` are already trained on a Colab T4 GPU; see section 2 and the repository Results table.

Optional future enhancement: export the trained probe classifiers and load them in `src/infer.py` so Analyse's gender/style/RT60 values come from the probes instead of the current acoustic estimates.
