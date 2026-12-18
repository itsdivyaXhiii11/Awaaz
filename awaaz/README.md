# Awaaz

**Split any voice into words, speaker, style and room.**

Awaaz takes a speech clip and separates it into four independent codes: **content** (what is said), **speaker** (who says it), **style** (how it is said) and **room** (where it was recorded). Change one code and rebuild the audio, for example the same words in another voice, or the same clip in a bigger room.

Built for SIC AI Hackathon 4, Problem 3 (Speech Disentanglement).

> **Status:** in development. Results are added to this README as soon as the evaluation finishes.

## Demo

The app has four tabs:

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

Training uses pairs of clips that differ in only one factor, adversarial probes (gradient reversal) and a cross-covariance penalty to stop one code from carrying another's information. Details are in [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

## Quick start

Requires Python 3.10 or newer.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements/app.txt
python app.py
```

Download the trained weights from the link in [ckpt/README.md](ckpt/README.md) and place them in `ckpt/`.

To train or evaluate, install `requirements/train.txt` or `requirements/eval.txt`. Training needs a GPU, for example Colab or Kaggle.

## Repository layout

```
app.py            Gradio app
src/              data, model, losses, training, evaluation and inference code
configs/          settings for data, training and the app
requirements/     packages for training, evaluation and the app
data/             dataset notes (the data itself is not stored in git)
ckpt/             trained weights link
results/          evaluation outputs
examples/         short clips for the demo
tests/            interface checks
docs/             architecture, slides, demo video link
```

Who owns which file is listed in [OWNERS.md](OWNERS.md).

## Data

Awaaz uses SynSpeech (CC BY 4.0) for speech and RIR-Mega (CC BY-NC 4.0, non-commercial) for room impulse responses. See [data/README.md](data/README.md).

## Results

To be added after evaluation.

## Limitations

- The content code is aligned to time, so it may carry some timing information about style.
- SynSpeech has 25 synthetic speakers, so generalisation to real speakers is limited.
- Rooms are simulated, not recorded.

## Team

Add the names of the three team members here.

## License

Code is released under the [MIT License](LICENSE). The datasets and pretrained models keep their own licences.

## Acknowledgements

SynSpeech, RIR-Mega, WavLM, HiFi-GAN and SpeechBrain.
