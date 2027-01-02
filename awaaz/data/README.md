# Data
<!-- Owner: A -->

Datasets are **not** stored in git. Download them into `data/raw/` and run Member A's preparation step to generate `data/processed/metadata.csv`, `data/processed/rirs.csv`, `data/processed/splits.json`, and `data/processed/room_presets.json`.

| Dataset | Use | Licence | Size |
|---|---|---|---|
| [SynSpeech Medium](https://zenodo.org/records/14050653) | Speech: 25 speakers (15 F, 10 M), 4 styles (`default`, `friendly`, `sad`, `whispering`), 16 kHz | CC BY 4.0 | ~11.5 GB (`data.tar.gz`) + ~9.1 MB metadata |
| [RIR-Mega](https://huggingface.co/datasets/mandipgoswami/rirmega) | Synthetic room impulse responses (`data/audio/rir_output_1k`: 1,000 wavs + `metadata.csv`) | CC BY-NC 4.0 (non-commercial) | ~176 MB |

## Download instructions

### 1. SynSpeech Medium
Download from Zenodo record `14050653` (manual browser download; Zenodo blocks scripted requests with HTTP 403):
- `synspeech_Medium_Metadata.csv` -> `data/raw/synspeech/synspeech_Medium_Metadata.csv`
- `data.tar.gz` -> extract into `data/raw/synspeech/` (needed only when loading speech waveforms for training/eval)

### 2. RIR-Mega (`rir_output_1k` — includes actual `.wav` files)
Using `huggingface_hub` (from `requirements/eval.txt`):
```bash
python -c "from huggingface_hub import snapshot_download; snapshot_download('mandipgoswami/rirmega', repo_type='dataset', allow_patterns=['data/audio/rir_output_1k/**'], local_dir='data/raw/rirmega')"
```

*(Note: `data-mini` only contains metadata CSV with no `.wav` files, so `configs/data.yaml` uses `data/audio/rir_output_1k`.)*

## Build metadata, verify shared sentences & create disjoint splits

```bash
cd awaaz
python -m src.data --config configs/data.yaml --mode prepare
python -m src.data --config configs/data.yaml --mode verify
```

## Processed CSV schema (`data/processed/metadata.csv`)

| Column | Description |
|---|---|
| `path` | Absolute path to the 16 kHz speech wav |
| `text` | Normalized transcript text (from SynSpeech `speech_content`) |
| `sentence_id` | Stable SHA-1 ID for the normalized sentence (used for shared-sentence checks and splits) |
| `speaker` | Speaker ID (string, from SynSpeech `speaker_id`) |
| `gender` | Speaker gender label (`f` / `m`, from SynSpeech `speaker_gender`) |
| `style` | Speaking style (`default`, `friendly`, `sad`, `whispering`, from SynSpeech `speaking_style`) |
| `room_id` | Assigned room impulse response ID from RIR-Mega |
| `rir_path` | Path to the assigned RIR wav |
| `rt60` | Room reverberation time RT60 in seconds |
| `split` | `train`, `val`, `test`, `speaker_probe`, or `unused` |

## Verified real-data check (`seed: 0`)

Verified locally with `python -m src.data --config configs/data.yaml --mode prepare` and `--mode verify` (raw & processed files are **not** committed to git):

### SynSpeech Medium metadata (`synspeech_Medium_Metadata.csv`)
- **Rows:** 50,000 (0 nulls)
- **Speakers:** 25 (15 F, 10 M)
- **Styles:** 4 (`default`, `friendly`, `sad`, `whispering` — 12,500 clips each)
- **Unique sentences:** **452 normalized** (453 raw), **not 500** — several sentences repeat 2–3 times per `(speaker, style)` slot. Splitting by `sentence_id` (not row index) guarantees zero duplicate-sentence leakage.
- **Shared sentences:** **452 / 452 (100%)** are shared by **all 25 speakers**.
- **Complete style groups:** **11,300 / 11,300** `(speaker, sentence)` groups contain all 4 styles.
- **Real column names mapped in `src/data.py`:** `speaker_id`, `speaker_gender`, `speaker_file_path`, `speech_content`, `speaking_style`.

### RIR-Mega (`data/audio/rir_output_1k`)
- **Rooms:** 1,000 `.wav` files downloaded (~176 MB) with `metadata.csv`.
- **Disjoint split (`seed: 0`):** 5 held-out speakers, 50 held-out sentences, 200 held-out rooms.

### Verified disjoint split counts (`verify_splits()` passed)
| Split | Rows | Description |
|---|---|---|
| `train` | 29,880 | Train speakers × train sentences × train rooms only |
| `val` | 216 | Val speakers × val sentences × val rooms only |
| `test` | 1,160 | **Only** held-out speakers, sentences & rooms |
| `speaker_probe` | 4,176 | Known (`train`) speakers on held-out (`test`) sentences |
| `unused` | 14,568 | Mixed rows excluded to prevent any leakage |

### Single-factor pair verification (`verify_pairs()` passed)
- Verified 50/50 pairs each for `speaker`, `style`, `room`, and `content` on `train`.

### Held-out room presets (`test` split only)
| Preset | Room ID | Family | Metadata RT60 | `estimate_rt60()` check |
|---|---|---|---|---|
| `small_room` | `rir_000560` | `office_small` | 0.249 s | 0.261 s |
| `classroom` | `rir_000692` | `classroom` | 0.577 s | 0.604 s |
| `hall` | `rir_000631` | `warehouse` | 1.428 s | 1.349 s |

> **Important:** Do **not** commit `data/raw/` or `data/processed/`. Data preparation was verified on Colab (counts above); raw and processed files stay local/Drive and are never committed. Model evaluation on the test split is the remaining step after the `baseline` run.
