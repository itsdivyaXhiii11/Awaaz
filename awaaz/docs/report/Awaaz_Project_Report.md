# Awaaz

## Split any voice into words, speaker, style and room

**Project Report  ·  Architecture and Hands-On Implementation**

- SIC AI Hackathon 4  ·  Problem 3: Speech Disentanglement
- Team: Divyanshi Singh, Jhanvi Rani, Srishti Bharti
- Repository: github.com/itsdivyaXhiii11/Awaaz
- Document version 1.0  ·  January 2027


---

## Contents

- 1. Executive Summary
- 2. Introduction and Problem Statement
- 3. System Architecture
- 4. Data Pipeline
- 5. Model Architecture
- 6. Training and Disentanglement
- 7. Implementation Details
- 8. Evaluation Methodology
- 9. Testing and Verification
- 10. Current Status and Deployment Readiness
- 11. Limitations and Future Work
- 12. Team Contributions
- 13. Conclusion
- References
- Appendix A. Quickstart and Command Reference
- Appendix B. Configuration and API Reference
- Appendix C. Ownership Map and Glossary


---

## 1. Executive Summary

Awaaz is a speech-disentanglement system that separates a 16 kHz speech clip into four independent codes: content (what is said), speaker (who says it), style (how it is said) and room (where it was recorded). Changing one code and rebuilding the audio produces an edited clip without re-recording.

The project was built for SIC AI Hackathon 4, Problem 3 (Speech Disentanglement). It combines a frozen WavLM encoder, four lightweight prediction heads, a shared mel decoder and a pretrained HiFi-GAN vocoder. Disentanglement is encouraged during training with single-factor pairs, pair consistency, adversarial probes using gradient reversal and a cross-covariance penalty.

The implementation covers the complete workflow: data preparation and split verification, training and checkpoint management, probing and evaluation, inference, a four-tab Gradio application, a nine-page web UI with a standard-library JSON backend, and a command-line example. The automated suite contains 48 passing tests and Ruff reports no issues. Real runtime smoke checks confirm that WavLM, the mel decoder, HiFi-GAN vocoding, the Gradio app, the web API and the CLI example all execute.

Data preparation was verified on Google Colab and the `v1` and `final` runs were trained on a Colab T4 GPU. The `baseline` run and the held-out test-split evaluation are pending, so this report deliberately does not report evaluation numbers, probe heatmaps or checkpoint links. No metrics have been estimated or hand-edited.

- **Four codes:** content `(T,)` int64, speaker `(192,)`, style `(64,)`, room `(64,)`.
- **Four trainable heads + decoder:** only the heads, decoder and probe MLPs are trained; WavLM remains frozen.
- **Training recipe:** mel L1 + CTC + pair consistency + adversarial probes + cross-covariance, with baseline/v1/final ablations.
- **Interfaces:** `app.py` (Gradio), `web_app.py` + `ui/` (web UI/API), `examples/analyse_clip.py` (CLI).
- **Quality:** 48 tests pass, Ruff clean, ownership enforced by CODEOWNERS.

## 2. Introduction and Problem Statement

### 2.1 Problem context

A recorded voice contains multiple factors at once. The words spoken, the identity of the speaker, the speaking style and the acoustics of the room are mixed into a single waveform. Changing one factor normally requires recording again, and a conventional autoencoder can reconstruct audio while keeping those factors entangled. If the room code also carries speaker identity, for example, changing the room will unintentionally change the voice.

Speech disentanglement addresses this by learning a representation in which each factor has its own editable code. The representation should preserve enough information to reconstruct the clip while keeping the factors independent enough that editing one code leaves the others unchanged.

### 2.2 Objectives and scope

- Encode a 16 kHz mono clip (up to 10 seconds) into four explicit codes: content, speaker, style and room.
- Reconstruct audio from the four codes using a mel decoder and a pretrained HiFi-GAN vocoder.
- Train on single-factor pairs so that changed factors are encoded while shared factors remain consistent.
- Discourage leakage between codes using adversarial probes and cross-covariance.
- Provide usable interfaces: a Gradio app, a multi-page web UI with JSON API, and a reproducible CLI example.
- Provide evaluation probes and metrics that measure both reconstruction quality and cross-factor leakage.
- Keep datasets, checkpoints and generated artifacts out of version control and make ownership explicit through `.github/CODEOWNERS`.

### 2.3 Success criteria

The primary evaluation criterion is that each code predicts its own factor best: the diagonal of the probe leakage matrix should dominate every row. A stretch target is that off-diagonal leakage remains within 10 percentage points of chance. Swap evaluation also checks that the target factor moves toward donor B while non-target factors stay anchored to clip A, with content preservation measured through WER/CER increase on swaps.

| Requirement | How it is checked |
|---|---|
| Code completeness | All four codes returned with documented shapes by `src.model.encode`. |
| Reconstruction | Mel L1 training loss; STOI/PESQ in `src.eval`. |
| Content preservation | Greedy CTC transcripts; WER/CER on reconstruction and swaps. |
| Speaker fidelity | Held-out speaker EER on speaker codes. |
| Style and room | Style Macro-F1; RT60 MAE/RMSE/Pearson r. |
| Disentanglement | Linear probe leakage matrix; off-diagonal mean; baseline comparison. |
| Usability | Gradio tabs, web UI/API, CLI example and automated interface tests. |

*Table 1. Project requirements and verification methods.*

## 3. System Architecture

Awaaz is organised as a small set of modules with stable contracts. The model pipeline is deliberately narrow: a frozen encoder, four heads, a shared mel decoder and a pretrained vocoder. The application layer calls the same inference functions from both the Gradio app and the web backend.

![Figure 1. Awaaz end-to-end architecture: frozen WavLM, four heads, shared mel decoder, HiFi-GAN vocoder, training signals and user interfaces.](assets/architecture.png)

*Figure 1. Awaaz end-to-end architecture: frozen WavLM, four heads, shared mel decoder, HiFi-GAN vocoder, training signals and user interfaces.*

### 3.1 Design principles

- **Frozen encoder, lightweight trainable core.** WavLM base-plus provides rich frame representations; training only the heads, decoder and probe MLPs keeps checkpoints small and training feasible on a single T4 GPU.
- **Explicit factor interfaces.** The four code dictionary is the contract between the model, training, evaluation and app layers.
- **Single ownership per file.** Every file maps to exactly one owner in `.github/CODEOWNERS`; tests enforce this mapping.
- **Honest status reporting.** The app warns when a checkpoint is missing, Results shows an awaiting-results state, and the report does not invent numbers.
- **No committed datasets or weights.** Raw/processed data stay on Drive/Colab and weights are distributed separately from git.

### 3.2 End-to-end data flow

1. Audio is loaded as mono 16 kHz float32 and converted to an 80-bin log-mel using HiFi-GAN-compatible settings.
2. Frozen WavLM produces frame-level representations at 50 frames per second.
3. Four heads produce content character logits/ids and continuous speaker, style and room vectors.
4. The mel decoder combines content embeddings with projected speaker, style and room vectors and outputs an 80-bin log-mel at 62.5 frames per second.
5. The pretrained HiFi-GAN vocoder converts the log-mel into a 16 kHz waveform.
6. The application returns a transcript/estimates/spectrogram for Analyse, or a rebuilt WAV for Swap and Room Changer.

### 3.3 Module boundaries and ownership

| Layer | Modules | Responsibility | Owner |
|---|---|---|---|
| Audio and inference | src/audio.py, src/infer.py | load_wav, mel, vocode, analyse, swap_clips, change_room, results helpers | C |
| Model and training | src/model.py, src/losses.py, src/train.py | WavLM wrapper, four heads, decoder, losses, training loop, checkpoints | B |
| Data and evaluation | src/data.py, src/probes.py, src/eval.py | prepare/verify data, pairs, linear probes, metrics and comparisons | A |
| Applications | app.py, web_app.py, ui/, examples/ | Gradio tabs, HTTP/JSON backend, nine static pages, CLI recipes | C |
| Contracts and configs | configs/, tests/, docs/ | YAML settings, automated tests, documentation and ownership | A / B / C |

*Table 2. Module responsibilities and owners.*

## 4. Data Pipeline

The data pipeline prepares speech and room impulse responses under `data/processed`, builds disjoint splits and constructs single-factor pairs. Raw archives and processed files are never committed to git.

### 4.1 Datasets

| Dataset | Role | Scale | Licence |
|---|---|---|---|
| SynSpeech Medium | Speech clips | 25 synthetic speakers (15 F, 10 M), 452 shared sentences, 4 styles, 16 kHz | CC BY 4.0 |
| RIR-Mega (rir_output_1k) | Room impulse responses | 1,000 synthetic RIR WAV files with RT60 metadata | CC BY-NC 4.0 |

*Table 3. Datasets used for training and evaluation.*

### 4.2 Disjoint splits

Splits are created with seed 0 and hold out 5 speakers, 50 sentences and 200 rooms (20 percent). `verify_splits()` enforces zero overlap, including grouping duplicate sentences by `sentence_id`. The verified clip counts are:

| Split | Clips | Purpose |
|---|---|---|
| train | 29,880 | Fit heads, decoder and adversarial probe MLPs. |
| val | 216 | Checkpoint selection and early stopping. |
| test | 1,160 | Held-out speakers, sentences and rooms for final evaluation. |
| speaker_probe | 4,176 | Known-speaker held-out sentences for speaker probing. |
| unused | 14,568 | Remaining prepared clips not used in the defined splits. |

*Table 4. Verified clip counts after data preparation on Colab.*

### 4.3 Single-factor pairs

A training pair contains two clips that share three factors and differ in exactly one. This gives the model a direct signal: the shared codes should match and the changed factor should carry the difference.

| Changed factor | Held fixed | Example |
|---|---|---|
| content | speaker, style, room | Same voice and room with a new sentence. |
| speaker | sentence, style, room | Same words and room with a new speaker. |
| style | speaker, sentence, room | Same speaker and words with a new style. |
| room | speaker, sentence, style | Same clip rendered through a different RIR. |

*Table 5. The four single-factor pair kinds returned by get_pairs(split, kind).*

`get_pairs(split, kind)` caps pairs at 1,000 train and 200 validation pairs per kind in the training configs. Room presets `small_room`, `classroom` and `hall` are selected strictly from held-out test rooms using target RT60 ranges. The preparation workflow is:

```bash
python -m src.data --config configs/data.yaml --mode prepare
python -m src.data --config configs/data.yaml --mode verify
```

*Listing 1. Prepare and verify data on a machine with the raw archives.*

`configs/data.yaml` defines raw and processed directories, held-out counts, dataset sources, room preset RT60 ranges, pair defaults and probe/evaluation settings. Prepared data was verified on Colab with the counts in Table 4; raw and processed data remain on Drive and are not part of the repository.

## 5. Model Architecture

The model is implemented in `src/model.py`. It wraps a frozen `microsoft/wavlm-base-plus` encoder and attaches four heads and a shared mel decoder. The encoder runs in evaluation mode and its parameters are not updated.

### 5.1 Encoder

For a waveform of length N samples at 16 kHz, WavLM produces T frames at 50 Hz, where `T = floor((N - 400) / 320) + 1`. The first 400 samples are dropped by the encoder. Frame-level representations feed all four heads, so the heads share one representation while producing separate outputs.

### 5.2 Four heads and codes

| Code | Shape | Type | Head and training signal |
|---|---|---|---|
| content | (T,) | int64 | Linear layer over WavLM frames; 29 classes (CTC blank + a-z + apostrophe); CTC loss. |
| speaker | (192,) | float32 | Attentive pooling over time + linear layer. |
| style | (64,) | float32 | Attentive pooling over time + linear layer. |
| room | (64,) | float32 | Attentive pooling over time + linear layer. |

*Table 6. Output codes and their prediction heads.*

### 5.3 Mel decoder and vocoder

The decoder takes the four-code dictionary. Content embeddings are projected and combined with projected speaker, style and room vectors, passed through two 5-wide convolutional blocks and linearly resampled from 50 Hz to 62.5 Hz. It outputs an 80-bin log-mel of shape `(80, ceil(T * 320 / 256))` in the settings expected by the pretrained `speechbrain/tts-hifigan-libritts-16kHz` vocoder. Because WavLM drops the first 400 samples, the decoder mel is one or two frames shorter than `audio.mel(wav)`; the reconstruction loss trims both targets to the shorter length.

### 5.4 Public interfaces and shape contract

```bash
from src import model

codes = model.encode(wav)
# content (T,) int64, speaker (192,), style (64,), room (64,)
mel = model.decode(codes)
# (80, ceil(T * 320 / 256)) log-mel
mixed = model.swap_codes(codes_a, codes_b, 'speaker')
text = model.ids_to_text(model.greedy_decode(logits))
```

*Listing 2. Core model contract used by training, evaluation and the app.*

### 5.5 Checkpointing and loading

Checkpoints store only the trainable model state (heads and decoder), adversarial probes, optimizer, scheduler, epoch, step, best validation loss, config and run name. The frozen WavLM encoder is not stored; it is rebuilt from the config. `model.trainable_state()` and `model.load_weights(path)` handle serialization. `model.get_model()` resolves the checkpoint in this order:

1. The `AWAZ_CHECKPOINT` environment variable, if set.
2. The `checkpoint:` entry in `configs/app.yaml`, which defaults to `ckpt/latest.pt`.
3. If no file exists, a warning is emitted and randomly initialised heads are used so the app can still start for smoke testing.

## 6. Training and Disentanglement

Training is config-driven and implemented in `src/train.py` with losses in `src/losses.py`. One optimizer step consumes `batch_size` pairs. The two batch-level disentanglement terms operate on the codes of all clips in the batch.

### 6.1 Objective terms

| Term | Weight | What it does |
|---|---|---|
| Mel L1 | 1.0 | Reconstruct `audio.mel(wav)` from `decode(encode(wav))`, trimmed to the shorter length. |
| CTC loss | 0.5 | Supervise the content head logits against the transcript from pair metadata. |
| Pair consistency | 0.5 | Average L1 between codes of shared factors across each pair (content logits trimmed to shorter sequence). |
| Adversarial probes | 0.05 | 12 small MLPs read one code and predict another factor through gradient reversal; probes learn to predict while heads hide. |
| Cross-covariance | 0.05 | Standardise codes across the batch and penalise the mean squared cross-covariance between every pair of codes. |

*Table 7. Training objective terms and weights in the final configuration.*

Both disentanglement terms are ramped linearly from zero to their configured weight over `ramp_steps = 2000` optimizer steps. This avoids destabilising early training while the reconstruction and content objectives are still forming.

### 6.2 Run configurations

| Run | Config | Consist. | Adv. | xCov | Status |
|---|---|---|---|---|---|
| baseline | configs/train_baseline.yaml | 0 | 0 | 0 | Training pending on GPU. |
| v1 | configs/train_v1.yaml | 0.5 | 0 | 0 | Trained on Colab T4. |
| final | configs/train_final.yaml | 0.5 | 0.05 | 0.05 | Trained on Colab T4. |

*Table 8. Ablation ladder: all runs share mel L1 = 1.0 and CTC = 0.5.*

`configs/train.yaml` holds the defaults and is identical in values to `configs/train_final.yaml`; a test enforces this consistency with the checkpoint documentation.

### 6.3 Optimisation and artifacts

- Optimizer: AdamW with learning rate `3e-4`, weight decay `0.01`.
- Schedule: linear warmup for 500 steps followed by cosine decay, stepped per optimizer step.
- Gradient clipping: `1.0`. Batch size: 8 pairs. Epochs: 30.
- Outputs per run: `ckpt/<run>/{last.pt,best.pt,log.jsonl}`.
- Resume support: `--resume` loads `last.pt`; `--epochs` and `--max-steps` support smoke tests such as `--epochs 1 --max-steps 5 --device cpu`.
- The training loop stops early with an informative message if prepared data or `audio.mel` is unavailable.

## 7. Implementation Details

### 7.1 Repository layout

| Path | Contents |
|---|---|
| src/audio.py | load_wav, mel, vocode, mel_to_figure; audio contract owner C. |
| src/model.py | WavLM encoder, four heads, mel decoder, encode/decode/swap_codes, checkpoint loading. |
| src/losses.py | mel L1, CTC, pair consistency, gradient reversal, adversarial probes, cross-covariance. |
| src/train.py | Config-driven training loop, optimizer/scheduler, checkpoint save/resume, preflight. |
| src/data.py | Dataset preparation, split verification, pair construction. |
| src/probes.py | Linear probes, leakage matrix and probe artifact writer. |
| src/eval.py | Metrics, swap evaluation, run comparison, listening-test template. |
| src/infer.py |  analyse, swap_clips, change_room and results helpers. |
| app.py / web_app.py | Gradio tabs and standard-library HTTP/JSON server. |
| ui/ | Nine static pages, awaaz-api.js live wiring, local images. |
| examples/ | analyse_clip.py CLI and README recipes. |
| configs/ | data.yaml, train*.yaml and app.yaml. |
| tests/ | 48 automated tests covering data, model, audio, inference, UI/API and ownership. |
| docs/ | Architecture, report, presentation, slide notes and setup documentation. |

*Table 9. Repository layout.*

### 7.2 Inference pipeline

![Figure 2. Interface and inference flow across the Gradio app, web UI/API and core modules.](assets/interfaces.png)

*Figure 2. Interface and inference flow across the Gradio app, web UI/API and core modules.*

`src/infer.py` implements the shared inference layer. Its main behaviours are:

1. `analyse(path)` loads audio, encodes it with the real model, decodes a greedy CTC transcript, computes acoustic estimates and returns metadata plus a spectrogram figure. Gender uses an autocorrelation F0 estimate with a 165 Hz threshold, style uses voiced fraction and F0 coefficient of variation, and blind RT60 uses envelope decay.
2. `swap_clips(a, b, factor, alpha)` swaps one code from clip B into clip A. Continuous speaker/style/room vectors are linearly blended by `alpha`; content switches at `alpha >= 0.5`. The mixed codes are decoded and vocoded.
3. `change_room(path, room)` resolves a room preset from `data/processed/room_presets.json` or searches `data/raw/rirmega` for the RIR, then applies FFT convolution with direct-path alignment, energy normalisation and peak 0.95.
4. Result helpers read `results/<run>_report.json` and comparison summaries without inventing numbers.

> **Implementation note: Analyse estimates**  
> Analyse's gender, style and RT60 values are acoustic heuristics; they are not calibrated probe classifiers. The transcript and the swapped/room audio come from the real model and RIR paths. Exporting trained probe classifiers is listed as an optional future enhancement.

### 7.3 Gradio application

`app.py` provides four tabs using Gradio. Each tab includes clear status and a missing-checkpoint warning when applicable:

| Tab | Function |
|---|---|
| Analyse | Upload/record a clip; show transcript, acoustic estimates, spectrogram and waveform. |
| Swap Lab | Choose clip B and factor; blend with alpha; receive swapped audio and figures. |
| Room Changer | Choose small room, classroom or hall; convolve with the held-out RIR preset. |
| Results | Load `results/<run>_report.json` and comparison summary; show awaiting state when absent. |

*Table 10. Gradio tabs.*

### 7.4 Web UI and JSON API

`web_app.py` uses only the Python standard library (`ThreadingHTTPServer`). It serves the static pages in `ui/` and exposes JSON endpoints used progressively by `ui/awaaz-api.js` on Analyse, Swap Lab, Room Changer and Results. The nine pages are Home, Analyse, Swap Lab, Room Changer, Results, Listening Room, How It Works, Help Centre and Appearance & Frequency Settings.

| Method | Endpoint | Purpose |
|---|---|---|
| GET | /api/health | Service status and checkpoint information. |
| GET | /api/results | Evaluated runs and report summaries from `results/`. |
| GET | /api/presets | Available room presets. |
| POST | /api/analyse | Base64 audio input; returns analysis JSON and figures/spectrogram. |
| POST | /api/swap | Two base64 clips, factor and alpha; returns mixed WAV. |
| POST | /api/room | Base64 clip and room preset; returns convolved WAV. |

*Table 11. JSON API endpoints.*

The API accepts base64 audio/JSON payloads with a 25 MB request cap, returns 16-bit WAV audio, cleans up temporary files, blocks path traversal and binds `127.0.0.1:7861` by default. The CLI supports `--host` and `--port` for container or remote deployment. `ui/` uses local images under `ui/images/` and a progressively enhanced JavaScript layer; the Results page hides illustrative placeholder sections once live reports exist.

### 7.5 Command-line example and supporting docs

`examples/analyse_clip.py` demonstrates loading a clip, writing analysis JSON and a spectrogram, and swapping a factor with a donor clip. `examples/README.md` contains Python and curl recipes. `requirements/` separates app, training and evaluation dependencies. `docs/ARCHITECTURE.md` describes the model contracts and training details; `docs/presentation.pptx` is the companion architecture and hands-on deck.

## 8. Evaluation Methodology

Evaluation is implemented in `src/probes.py` and `src/eval.py`. It measures both whether audio reconstruction and swaps work and whether factors leak into each other's codes.

| Area | Metrics |
|---|---|
| Content | WER and CER on reconstructed transcripts and swaps. |
| Speaker | Cosine-similarity EER on held-out speaker codes. |
| Style and gender | Accuracy and Macro-F1. |
| Room | RT60 MAE, RMSE, maximum error and Pearson r. |
| Audio quality | STOI and PESQ on reconstructed audio. |
| Disentanglement | Linear probe leakage matrix for every factor on every code; off-diagonal mean. |
| Swaps | Target factor moves toward donor B while non-target factors stay anchored to A. |
| Listening test | Template of 20 blind clips written to results/. |

*Table 12. Evaluation metrics.*

### 8.1 Probe leakage matrix

For each factor (content, speaker, style, room), a linear probe is trained on one code and then used to score every code. In a disentangled representation the probe trained for content should predict the content code best, the speaker probe should predict the speaker code best, and likewise for style and room. The diagonal of the matrix should dominate each row; low off-diagonal values mean less leakage. Comparison mode subtracts baseline results from the candidate and writes a summary.

### 8.2 Evaluation commands and artifacts

```bash
# Evaluate one run on the held-out test split
AWAZ_CHECKPOINT=ckpt/final/best.pt \
  python -m src.eval --config configs/data.yaml \
  --mode eval --prefix final --split test

# Compare baseline and final
python -m src.eval --config configs/data.yaml --mode compare \
  --baseline results/baseline_report.json \
  --candidate results/final_report.json
```

*Listing 3. Evaluation workflow once checkpoints are available.*

- `results/<run>_report.json` — per-run metrics and metadata.
- `results/<run>_probe_heatmap.png` — probe leakage heatmap.
- `results/comparison_summary.md` and `.json` — candidate versus baseline.
- `results/listening_test_template.csv` — blind listening-test template.

> **Reporting policy**  
> No evaluation numbers are shown in this report until `src.eval` runs on the held-out test split with real checkpoints. The Results UI shows an awaiting-results state when reports are absent.

## 9. Testing and Verification

### 9.1 Automated tests

The test suite contains 48 passing tests. `ruff check .` reports no issues and `node --check ui/awaaz-api.js` confirms the JavaScript syntax is valid.

| Test area | Coverage highlights |
|---|---|
| Data | Split invariants, pair construction, metadata schema, leakage-free checks. |
| Model and losses | Encode/decode shapes, swap logic, CTC, consistency, gradient reversal, one full optimizer step on synthetic pairs with real `audio.mel`, checkpoint save/load. |
| Audio | load_wav for file/tuple/resample/stereo/silence, mel shape, vocoder contract. |
| Inference and API | analyse, swap, change_room, results helpers, web API payloads, HTTP round-trips, base64 audio. |
| UI | Nine UI pages exist, local image references resolve, wired pages load `awaaz-api.js`, endpoints referenced and live-state behaviour present. |
| Ownership | Every file maps to exactly one CODEOWNERS rule; generated caches ignored. |

*Table 13. Automated test coverage.*

### 9.2 Runtime verification performed

| Check | Result |
|---|---|
| Gradio app launch | `app.py` served HTTP 200 at `127.0.0.1:7860`. |
| HiFi-GAN vocode | `audio.vocode` returned a finite 16 kHz float32 waveform. |
| WavLM inference | Real `infer.analyse` and `swap_clips` ran end-to-end with the real encoder and vocoder; untrained heads and missing-checkpoint warning confirmed as expected. |
| CLI example | `examples/analyse_clip.py` produced analysis JSON, spectrogram PNG and swapped WAV on a synthetic clip. |
| Web API | Health, results, presets and base64 audio payloads exercised by tests. |

*Table 14. Runtime smoke checks performed on real code paths.*

### 9.3 Reproducing checks

```bash
pytest -q
ruff check .
node --check ui/awaaz-api.js
```

*Listing 4. Test and lint commands.*

## 10. Current Status and Deployment Readiness

### 10.1 Status summary

| Component | Status |
|---|---|
| Codebase (A/B/C) | Complete: audio, model, losses, training, data, probes, evaluation, inference, Gradio, web backend/UI and CLI. |
| Data preparation | Verified on Colab; raw and processed data stay on Drive and are not committed. |
| Training runs | `v1` and `final` trained on Colab T4; `baseline` pending. |
| Evaluation | Pending on the held-out test split after the baseline run; real reports, heatmaps and comparison summary not generated yet. |
| Checkpoints | Stored on Drive/Colab, not in git; `ckpt/latest.pt` absent, so the app warns and uses untrained heads. |
| Room preset data | `data/processed/room_presets.json` and RIR WAVs are not committed; Room Changer needs them supplied on a fresh machine. |
| Automated tests | 48 passed; Ruff clean. |
| Presentation and report | `docs/presentation.pptx` (14 slides, speaker notes) and this report are in the repository. |

*Table 15. Current project status.*

> **What is already deployable**  
> The application code can run as a demo service now. `web_app.py --host 0.0.0.0 --port $PORT` serves the web UI and API, and `app.py` serves the Gradio app (set `GRADIO_SERVER_NAME=0.0.0.0` and `GRADIO_SERVER_PORT` on cloud hosts). Meaningful outputs still require a trained checkpoint and room preset data.

### 10.2 Deployment requirements and gaps

- **Trained checkpoint:** copy `final/best.pt` to `ckpt/latest.pt` or mount it and set `AWAZ_CHECKPOINT` to the local path. The code currently has no Hugging Face Hub downloader.
- **Room presets:** bundle `data/processed/room_presets.json` and the three RIR WAVs under the expected paths, or add a startup download step.
- **Evaluation artifacts:** add `results/<run>_report.json` and comparison files to populate the Results tab.
- **First-run downloads:** WavLM (~380 MB) and HiFi-GAN (~50 MB) are downloaded from Hugging Face on first use; pre-cache them in a container/space image.
- **Packaging:** there is no Dockerfile, Procfile or HF Spaces configuration yet; `requirements/app.txt` is largely unpinned. Add a Dockerfile/Space config and pin versions for reproducible deploys.
- **Operational hardening:** no authentication, HTTPS or rate limiting; the stdlib server and Gradio app are demo-grade. The UI loads Tailwind CDN and Google Fonts, so offline styling degrades.
- **Compute:** CPU inference works for short clips but is slow; a GPU is not required for inference. A free CPU Space with sufficient RAM can host a demo.

### 10.3 Recommended deployment path

1. Run `src.eval` for all three checkpoints and commit only the resulting small JSON/Markdown/PNG report artifacts under `results/` (never checkpoints/data).
2. Publish `final/best.pt` to Hugging Face or another artifact host and add a download step or documented manual copy to `ckpt/latest.pt`.
3. Bundle the three preset RIR WAVs and `room_presets.json` into the deployment image or a small download script.
4. Package with a Dockerfile or Hugging Face Space: install `requirements/app.txt`, pre-cache WavLM/HiFi-GAN, set `AWAZ_CHECKPOINT`, bind `0.0.0.0` and expose the chosen port (`web_app.py` 7861 or Gradio 7860).
5. Add authentication/rate limiting only if the demo is exposed beyond a controlled demo environment.

## 11. Limitations and Future Work

| Limitation | Impact | Future work |
|---|---|---|
| Frame-aligned content | Speaking rate and pauses can still carry style cues. | Richer temporal pooling, style-invariant augmentation and probe checks. |
| Synthetic speech and rooms | 25 synthetic speakers and simulated RIRs may not generalise to real recordings. | Validate on real speech and additional RIR datasets within licence terms. |
| Frozen WavLM encoder | Limits adaptation and may cap disentanglement quality. | Evaluate partial or full fine-tuning with available compute. |
| Acoustic estimates in Analyse | Gender/style/RT60 use heuristics rather than calibrated probe models. | Export trained probe classifiers from eval and load them in `src/infer.py`. |
| Room code is coarse | A 64-d room code evaluated via RT60 is a summary of room acoustics. | Explore richer acoustic descriptors and RIR conditioning. |
| Deployment overhead | Large torch/WavLM/HiFi-GAN stack, first-run downloads and missing bundled presets. | Pre-cache weights, bundle RIR presets and add Dockerfile/Space packaging. |
| Licensing | RIR-Mega is CC BY-NC 4.0 and datasets/weights are not in git. | Document asset sources and keep distribution non-commercial. |

*Table 16. Limitations and mitigations.*

## 12. Team Contributions

| Member | Responsibilities | Key deliverables |
|---|---|---|
| Divyanshi Singh | Model, training, checkpointing | WavLM wrapper, four heads and mel decoder, disentanglement losses, training loop, run configs, checkpoint loading and tests. |
| Jhanvi Rani | Data, probes, evaluation | Data preparation and split verification, single-factor pairs, linear probes, metrics, comparison tooling and evaluation tests. |
| Srishti Bharti | Audio, inference, app, web UI, docs | `src/audio.py`, `src/infer.py`, Gradio app, web backend and nine-page UI, examples, setup docs, presentation and report. |

*Table 17. Team roles and deliverables.*

File ownership is recorded in `.github/CODEOWNERS` and `OWNERS.md`. The ownership test ensures every file has exactly one owner, and contributions follow `CONTRIBUTING.md` with one pull request per task.

## 13. Conclusion

Awaaz delivers a complete, tested speech-disentanglement stack: a frozen WavLM encoder with four explicit codes, a shared mel decoder and HiFi-GAN vocoder, a disentanglement training objective, data preparation and probing/evaluation tooling, and usable Gradio, web and CLI interfaces. The implementation is complete for the non-training-dependent scope, and real runtime checks confirm the model, vocoder, API and UI wiring work.

The remaining work is well-defined: finish the `baseline` GPU run, evaluate all checkpoints on the held-out test split, publish checkpoint artifacts and populate the Results tables and UI from real reports. After that, bundling the checkpoint and RIR presets into a container or Hugging Face Space yields a fully functional deployed demo.

## References

1. SynSpeech Medium dataset, Zenodo record 14050653. https://zenodo.org/records/14050653 (CC BY 4.0).
2. RIR-Mega dataset (`rir_output_1k`), Hugging Face: https://huggingface.co/datasets/mandipgoswami/rirmega (CC BY-NC 4.0).
3. Microsoft WavLM (`microsoft/wavlm-base-plus`), Hugging Face Transformers.
4. HiFi-GAN vocoder (`speechbrain/tts-hifigan-libritts-16kHz`), SpeechBrain.
5. Awaaz repository: https://github.com/itsdivyaXhiii11/Awaaz.
6. Awaaz architecture notes: `docs/ARCHITECTURE.md`; setup notes: `docs/readme_parts/C_setup.md`.

## Appendix A. Quickstart and Command Reference

```bash
# 1. Environment
python -m venv .venv && source .venv/bin/activate
pip install -r requirements/app.txt

# 2. Web UI + JSON backend (port 7861)
python web_app.py --host 127.0.0.1 --port 7861

# 3. Gradio app (port 7860)
python app.py

# 4. One-clip CLI example
python examples/analyse_clip.py clip.wav \
  --spectrogram spec.png --swap-with donor.wav \
  --factor speaker --alpha 0.5 --out out.wav

# 5. Tests, lint and JS syntax
pytest -q && ruff check . && node --check ui/awaaz-api.js
```

*Listing 5. Five-command quickstart.*

```bash
# Training runs (GPU recommended; baseline pending)
python -m src.train --config configs/train_baseline.yaml --run-name baseline
python -m src.train --config configs/train_v1.yaml --run-name v1
python -m src.train --config configs/train_final.yaml --run-name final
python -m src.train --config configs/train_final.yaml --run-name final --resume

# Evaluation on test split
for run in baseline v1 final; do
  AWAZ_CHECKPOINT=ckpt/$run/best.pt \
    python -m src.eval --config configs/data.yaml \
    --mode eval --prefix $run --split test
done
```

*Listing 6. Training and evaluation command reference.*

## Appendix B. Configuration and API Reference

| Setting | Value |
|---|---|
| Encoder | `microsoft/wavlm-base-plus`, frozen, 50 frames/s |
| Sample rate | 16,000 Hz mono, maximum clip length 10 s |
| Audio features | n_fft 1024, hop_length 256, win_length 1024, 80 mels, 0–8000 Hz |
| Vocoder | `speechbrain/tts-hifigan-libritts-16kHz` |
| Checkpoint resolution | `AWAZ_CHECKPOINT` → `configs/app.yaml` checkpoint → warning |
| Room presets | small room, classroom, hall (held-out RIRs) |
| Web backend default | 127.0.0.1:7861; `--host` / `--port` options; 25 MB cap |
| Training defaults | batch 8 pairs, 30 epochs, lr 3e-4, wd 0.01, warmup 500, grad clip 1.0, ramp 2000 |
| Dependencies | requirements/app.txt, requirements/train.txt, requirements/eval.txt |

*Table 18. Key configuration defaults.*

## Appendix C. Ownership Map and Glossary

| Term | Meaning |
|---|---|
| Content code | Frame-aligned character sequence produced by the CTC head. |
| Speaker code | 192-dimensional vector representing voice identity. |
| Style code | 64-dimensional vector representing prompted speaking style. |
| Room code | 64-dimensional vector representing room acoustics. |
| Single-factor pair | Two clips that share three factors and differ in exactly one. |
| Probe leakage matrix | Scores from training a probe per factor and testing every code. |
| Gradient reversal | Identity in the forward pass and negated gradient in the backward pass. |
| RIR | Room impulse response used to convolve dry audio with room acoustics. |
| RT60 | Reverberation time; time for sound level to decay by 60 dB. |
| STOI / PESQ | Objective speech intelligibility and quality metrics. |
| EER | Equal error rate for speaker verification. |

*Table 19. Glossary.*

| Path | Owner | Rule |
|---|---|---|
| app.py, web_app.py, ui/, examples/, src/audio.py, src/infer.py, tests/test_audio.py, tests/test_infer.py, tests/test_ownership.py, README.md, docs/report/, docs/presentation.pptx | Srishti Bharti (C) | App, audio, inference, setup docs, repo meta, report and presentation. |
| src/model.py, src/losses.py, src/train.py, configs/train*.yaml, requirements/train.txt, ckpt/, tests/test_model.py, docs/ARCHITECTURE.md | Divyanshi Singh (B) | Model, losses, training, checkpoints and architecture notes. |
| src/data.py, src/probes.py, src/eval.py, configs/data.yaml, requirements/eval.txt, data/, results/, tests/test_data.py, docs/readme_parts/A_data_results.md | Jhanvi Rani (A) | Data, probes, evaluation, data and results directories. |

*Table 20. Ownership summary; exact rules live in .github/CODEOWNERS.*
