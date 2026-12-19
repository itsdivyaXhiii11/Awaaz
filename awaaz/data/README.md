# Data
<!-- Owner: A -->

Datasets are **not** stored in git. Download them into `data/raw/` and run Member A's preparation step to generate `data/processed/metadata.csv`, `data/processed/rirs.csv`, `data/processed/splits.json`, and `data/processed/room_presets.json`.

| Dataset | Use | Licence | Size |
|---|---|---|---|
| [SynSpeech Medium](https://zenodo.org/records/14050653) | Speech: 25 speakers, 500 shared sentences, 4 styles (`default`, `friendly`, `sad`, `whispering`), 16 kHz | CC BY 4.0 | ~11.5 GB (`data.tar.gz`) + ~9.1 MB metadata |
| [RIR-Mega](https://huggingface.co/datasets/mandipgoswami/rirmega) | Synthetic room impulse responses with room families and RT60 metrics | CC BY-NC 4.0 (non-commercial) | Variable (`data-mini` or `data/audio/rir_output_1k`) |

## Download instructions

### 1. SynSpeech Medium
Download from Zenodo record `14050653`:
- `synspeech_Medium_Metadata.csv` -> `data/raw/synspeech/synspeech_Medium_Metadata.csv`
- `data.tar.gz` -> extract into `data/raw/synspeech/`

### 2. RIR-Mega
Using `huggingface_hub` (from `requirements/eval.txt`):
```bash
python -c "from huggingface_hub import snapshot_download; snapshot_download('mandipgoswami/rirmega', repo_type='dataset', allow_patterns=['data-mini/**'], local_dir='data/raw/rirmega')"
```

## Build metadata, verify shared sentences & create disjoint splits

```bash
cd awaaz
python -m src.data --config configs/data.yaml --mode prepare
python -m src.data --config configs/data.yaml --mode verify
```

## Processed CSV schema (`data/processed/metadata.csv`)

| Column | Description |
|---|---|
| `path` | Relative or absolute path to the 16 kHz speech wav |
| `text` | Normalized transcript text |
| `sentence_id` | Stable hash/ID for the sentence (used for shared-sentence checks and splits) |
| `speaker` | Speaker ID |
| `gender` | Speaker gender label |
| `style` | Speaking style (`default`, `friendly`, `sad`, `whispering`) |
| `room_id` | Assigned room impulse response ID from RIR-Mega |
| `rir_path` | Path to the assigned RIR wav |
| `rt60` | Room reverberation time RT60 in seconds |
| `split` | `train`, `val`, or `test` |

## Verified RIR-Mega `data-mini` snapshot

Verified locally against `src.data.load_rirmega_metadata()` (not committed to git):
- **Rows:** 250 RIRs, 250/250 with valid `rt60` (`0.075 s` to `1.428 s`, median `0.367 s`)
- **Families:** `corridor` (60), `warehouse` (55), `office_small` (48), `classroom` (47), `living_room` (40)
- **Disjoint split (`seed: 0`):** `train` = 175 rooms, `val` = 25 rooms, `test` = 50 held-out rooms
- **Selected held-out presets (`test` split only):**
  - `small_room`: `rir_000496` (`office_small`, RT60 ≈ 0.249 s)
  - `classroom`: `rir_000363` (`classroom`, RT60 ≈ 0.493 s)
  - `hall`: `rir_000551` (`warehouse`, RT60 ≈ 1.206 s)

## Splits (disjoint guarantee)

No held-out speaker, sentence, or room appears in `train`:
- **Speakers:** 5 held out for `test` (2 for `val` where available, remainder in `train`).
- **Sentences:** 50 held out for `test` (25 for `val` where available, remainder in `train`).
- **Rooms:** 20% held out for `test` (10% for `val`, remainder in `train`).
- **Test clips** use **only** held-out speakers, held-out sentences, and held-out rooms.
- **Room presets** (`small_room`, `classroom`, `hall`) are selected exclusively from held-out `test` rooms.

> **SynSpeech status:** `synspeech_Medium_Metadata.csv` could not be fetched automatically (Zenodo returned HTTP 403). Download it manually from [Zenodo record 14050653](https://zenodo.org/records/14050653) into `data/raw/synspeech/`, then run `--mode prepare` and `--mode verify` to verify shared sentences and populate `data/processed/splits.json`. Do **not** commit `data/raw/` or `data/processed/`.
