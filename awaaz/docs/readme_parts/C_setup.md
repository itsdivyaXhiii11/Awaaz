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

python -m src.train --config configs/train.yaml --run-name final --device cuda
# after a Colab disconnect, continue from last.pt:
python -m src.train --config configs/train.yaml --run-name final --resume

python -m src.eval --config configs/data.yaml --mode eval --prefix final
```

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
shows placeholder values.

## 4. Run the app

```bash
python app.py
```

Gradio serves the UI at `http://127.0.0.1:7860` by default; call
`demo.launch(share=True)` for a public demo link.

| Tab | What it does |
|---|---|
| Analyse | Transcript, gender, style, estimated RT60, log-mel spectrogram |
| Swap Lab | Takes speaker, style or room from clip B and puts it into clip A; `alpha` blends the donor code |
| Room Changer | Re-records a clip in a `small room`, `classroom` or `hall` preset |
| Results | Leakage matrix and baseline comparison |

## 5. Tests

```bash
pytest -q
```

Expected: all tests pass. The ownership tests check that every file is covered by
`.github/CODEOWNERS`.

## 6. Current status of the app

All four tabs and the audio round-trip work today, and the vocoder runs with the
speechbrain HiFi-GAN checkpoint. Until a trained checkpoint and evaluation artifacts
are available, `analyse()` returns placeholder text/gender/style/RT60, `alpha` is not
yet blended into the swapped code, and `change_room()` rescales the mel instead of
using the room presets; the Results tab shows a placeholder row. Wiring the real
transcript, attributes, RT60 and results is C's follow-up once the final checkpoint
and `results/` exist.
