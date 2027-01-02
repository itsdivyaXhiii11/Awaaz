# Awaaz: who owns what

Every file has exactly one owner. Edit only your own files. To change someone else's, ask the owner.

| Owner | Files and folders |
|---|---|
| A | src/data.py, src/probes.py, src/eval.py, configs/data.yaml, requirements/eval.txt, data/, results/, tests/test_data.py, docs/readme_parts/A_data_results.md, docs/slides/A/, docs/video/A/ |
| B | src/model.py, src/losses.py, src/train.py, configs/train.yaml, configs/train_baseline.yaml, configs/train_v1.yaml, configs/train_final.yaml, requirements/train.txt, ckpt/, tests/test_model.py, docs/ARCHITECTURE.md, docs/readme_parts/B_model.md, docs/slides/B/, docs/video/B/ |
| C | app.py, web_app.py, ui/, src/__init__.py, src/audio.py, src/infer.py, configs/app.yaml, requirements/app.txt, examples/, tests/test_audio.py, tests/test_infer.py, tests/test_ownership.py, README.md, LICENSE, CONTRIBUTING.md, OWNERS.md, pyproject.toml, .editorconfig, .gitignore, .github/, docs/readme_parts/C_setup.md, docs/slides/C/, docs/video/C/, docs/presentation.pptx, docs/report/, docs/demo-video.md |

## Shared constants
`SAMPLE_RATE` and `MAX_SECONDS` live in `src/audio.py` (C). Everyone else imports them.

## Interfaces (the owner changes them, and announces it a day ahead)
- A: `get_pairs(split, kind)`
- B: `encode(wav)` and `decode(codes)`
- C: `load_wav(path)`, `mel(wav)` and `vocode(mel)`
