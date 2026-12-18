# Awaaz

**Split any voice into words, speaker, style and room.**

Awaaz takes a speech clip and separates it into four independent codes: **content** (what is said), **speaker** (who says it), **style** (how it is said) and **room** (where it was recorded). Change one code and rebuild the audio — for example, the same words in another voice, or the same clip in a bigger room.

Built for **SIC AI Hackathon 4, Problem 3 (Speech Disentanglement)**.

> **Project status:** in development. The repository currently contains the project scaffold, shared interfaces and interface tests. Model, training, evaluation and app implementations are in progress.

## Planned demo

The Gradio app (`app.py`) is designed around four tabs:

| Tab | What it does |
|---|---|
| Analyse | Shows the transcript, gender, style, estimated room reverberation (RT60) and spectrogram of a clip |
| Swap Lab | Takes the speaker, style or room from clip B and puts it into clip A |
| Room Changer | Re-records a clip in a small room, classroom or hall |
| Results | Shows the leakage matrix and the baseline comparison |

## How it works

```
audio -> frozen WavLM -> four heads -> mel decoder -> pretrained HiFi-GAN -> audio
                          |  content (CTC characters)
                          |  speaker (vector)
                          |  style   (vector)
                          |  room    (vector)
```

Training combines pairs of clips that differ in only one factor, adversarial probes (gradient reversal) and a cross-covariance penalty so that no code carries another factor's information. See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for the full pipeline.

## Repository layout

```
app.py            Gradio app entry point
src/              audio, data, model, losses, training, evaluation, probes and inference modules
configs/          settings for data, training and the app
requirements/     dependency lists for the app, training and evaluation
data/             dataset notes (the data itself is not stored in git)
ckpt/             trained weights notes (weights are not stored in git)
tests/            interface and ownership checks
docs/             architecture notes and README sections
```

File ownership and team working rules are described in [OWNERS.md](OWNERS.md) and [CONTRIBUTING.md](CONTRIBUTING.md).

## Getting started

Requires Python 3.10 or newer.

```bash
cd awaaz
python -m venv .venv
source .venv/bin/activate
```

Install the dependencies for the part you are working on:

| Task | Command |
|---|---|
| App / demo | `pip install -r requirements/app.txt` |
| Training (GPU recommended) | `pip install -r requirements/train.txt` |
| Evaluation | `pip install -r requirements/eval.txt` |

Run the interface tests:

```bash
pip install pytest
pytest
```

> **Note:** `app.py`, `src/train.py` and `src/eval.py` are placeholders at the moment. They will be runnable once the model and evaluation implementations are merged.

## Data

Awaaz uses **SynSpeech Medium** (CC BY 4.0) for speech and **RIR-Mega** (CC BY-NC 4.0, non-commercial) for room impulse responses. See [data/README.md](data/README.md) for download links and details.

Datasets, model weights and API keys are not stored in git. Trained weights will be linked from [ckpt/README.md](ckpt/README.md).

## Results

Evaluation has not been run yet. Metrics, leakage matrices, baseline comparisons and demo links will be added here once the evaluation pipeline is complete.

## Limitations

- The content code is aligned to time, so it may carry some timing information about style.
- SynSpeech has 25 synthetic speakers, so generalisation to real speakers is limited.
- Rooms are simulated, not recorded.

## Team

- **Divyanshi Singh**
- **Jhanvi Rani**
- **Srishti Bharti**

## Contributing

Contributions follow the file ownership rules in [OWNERS.md](OWNERS.md) and the workflow in [CONTRIBUTING.md](CONTRIBUTING.md). Please run `pytest` before opening a pull request.

## License

Code is released under the [MIT License](LICENSE). The datasets and pretrained models keep their own licences.

## Acknowledgements

SynSpeech, RIR-Mega, WavLM, HiFi-GAN and SpeechBrain.
