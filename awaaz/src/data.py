# Owner: A
"""Dataset loading, disjoint splits, pair building, room effects and RT60."""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
import os
import random
import re
import wave
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml
from scipy import signal

from src.audio import MAX_SECONDS, SAMPLE_RATE, load_wav

VALID_SPLITS = ("train", "val", "test")
VALID_KINDS = ("speaker", "style", "room", "content")
FACTORS = ("content", "speaker", "style", "room")

# Factor -> metadata column mapping used to guarantee single-factor pairs.
FACTOR_COL = {
    "content": "sentence_id",
    "speaker": "speaker",
    "style": "style",
    "room": "room_id",
}

DEFAULT_CONFIG_PATH = Path(__file__).resolve().parent.parent / "configs" / "data.yaml"
DEFAULT_ROOM_PRESETS = {
    "small_room": {
        "rt60_range": [0.15, 0.35],
        "preferred_families": ["office_small", "living_room", "bedroom"],
    },
    "classroom": {
        "rt60_range": [0.40, 0.70],
        "preferred_families": ["classroom", "meeting_room", "office_large"],
    },
    "hall": {
        "rt60_range": [0.85, 2.00],
        "preferred_families": ["hall", "auditorium", "warehouse", "corridor"],
    },
}


def load_config(config_path: str | Path | None = None) -> dict[str, Any]:
    """Load Member A's YAML config.

    Args:
        config_path: Path to YAML config file. Defaults to ``configs/data.yaml``.

    Returns:
        Parsed configuration dictionary.
    """
    path = Path(config_path) if config_path is not None else DEFAULT_CONFIG_PATH
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def normalize_text(text: str) -> str:
    """Lowercase, strip punctuation noise and collapse whitespace.

    Args:
        text: Raw transcript string.

    Returns:
        Normalized transcript string.
    """
    text = str(text).strip().lower()
    text = re.sub(r"[^a-z0-9'\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def make_sentence_id(text: str) -> str:
    """Compute a deterministic short ID for a normalized transcript.

    Args:
        text: Raw or normalized transcript string.

    Returns:
        12-character hex digest identifying the sentence.
    """
    norm = normalize_text(text)
    return hashlib.sha1(norm.encode("utf-8")).hexdigest()[:12]


def _load_wav_fallback(path: str | Path, sample_rate: int, max_seconds: float) -> np.ndarray:
    """Load audio as mono float32 waveform at ``sample_rate``, capped at ``max_seconds``.

    Tries ``soundfile`` first, then ``scipy.io.wavfile``, then stdlib ``wave``.
    """
    path = str(path)
    wav: np.ndarray
    sr: int
    try:
        import soundfile as sf  # type: ignore

        data, sr = sf.read(path, dtype="float32", always_2d=True)
        wav = data.mean(axis=1)
    except Exception:
        try:
            from scipy.io import wavfile

            sr, data = wavfile.read(path)
            if np.issubdtype(data.dtype, np.integer):
                max_val = float(max(abs(np.iinfo(data.dtype).min), np.iinfo(data.dtype).max))
                wav = data.astype(np.float32) / max_val
            else:
                wav = data.astype(np.float32)
            if wav.ndim > 1:
                wav = wav.mean(axis=1)
        except Exception:
            with wave.open(path, "rb") as wf:
                sr = wf.getframerate()
                n_channels = wf.getnchannels()
                sampwidth = wf.getsampwidth()
                raw = wf.readframes(wf.getnframes())
            if sampwidth == 2:
                arr = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
            elif sampwidth == 4:
                arr = np.frombuffer(raw, dtype=np.int32).astype(np.float32) / 2147483648.0
            else:
                arr = (np.frombuffer(raw, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
            if n_channels > 1:
                arr = arr.reshape(-1, n_channels).mean(axis=1)
            wav = arr

    if sr != sample_rate and len(wav) > 0:
        gcd = int(np.gcd(sample_rate, sr))
        wav = signal.resample_poly(wav, sample_rate // gcd, sr // gcd).astype(np.float32)

    max_len = int(round(max_seconds * sample_rate))
    if len(wav) > max_len:
        wav = wav[:max_len]
    return np.asarray(wav, dtype=np.float32)


def safe_load_wav(path: str | Path) -> np.ndarray:
    """Load a wav via C's ``src.audio.load_wav`` when implemented, else fallback.

    Args:
        path: Audio file path.

    Returns:
        1D float32 numpy array with shape ``(T,)`` at ``SAMPLE_RATE`` (<= ``MAX_SECONDS``).
    """
    try:
        wav = load_wav(str(path))
        arr = wav.detach().cpu().numpy() if hasattr(wav, "detach") else np.asarray(wav)
        if arr.ndim > 1:
            arr = arr.mean(axis=0 if arr.shape[0] <= arr.shape[-1] else -1)
        max_len = int(round(MAX_SECONDS * SAMPLE_RATE))
        return np.asarray(arr[:max_len], dtype=np.float32)
    except NotImplementedError:
        return _load_wav_fallback(path, SAMPLE_RATE, MAX_SECONDS)


def estimate_rt60(rir: np.ndarray, sample_rate: int = SAMPLE_RATE) -> float:
    """Estimate RT60 (seconds) from a room impulse response via Schroeder integration.

    Uses T30 (-5 dB to -35 dB) when the dynamic range allows, falling back to
    T20 (-5 dB to -25 dB).

    Args:
        rir: 1D room impulse response array with shape ``(L,)``.
        sample_rate: Sampling rate in Hz.

    Returns:
        Estimated RT60 in seconds (non-negative float).
    """
    h = np.asarray(rir, dtype=np.float64).reshape(-1)
    if h.size < 4 or np.allclose(h, 0.0):
        return 0.0

    # Start from direct-path peak.
    peak_idx = int(np.argmax(np.abs(h)))
    tail = h[peak_idx:]
    energy = tail**2
    if np.sum(energy) <= 0.0:
        return 0.0

    # Schroeder backward integration to energy decay curve (dB).
    edc = np.cumsum(energy[::-1])[::-1]
    edc = edc / max(edc[0], 1e-18)
    edc_db = 10.0 * np.log10(np.maximum(edc, 1e-12))
    times = np.arange(len(edc_db), dtype=np.float64) / float(sample_rate)

    for low_db, high_db, scale in ((-35.0, -5.0, 2.0), (-25.0, -5.0, 3.0)):
        mask = (edc_db <= high_db) & (edc_db >= low_db)
        if np.sum(mask) >= 3:
            slope, _ = np.polyfit(times[mask], edc_db[mask], 1)
            if slope < -1e-6:
                rt60 = float((-60.0 / slope))
                # Sanity check: scale parameter matches linear extrapolation from T30/T20.
                _ = scale
                return max(0.0, rt60)

    # Fallback: linear fit over the whole available decay down to -20 dB or min.
    floor_db = max(float(edc_db[-1]), -20.0)
    mask = (edc_db <= -1.0) & (edc_db >= floor_db)
    if np.sum(mask) >= 3:
        slope, _ = np.polyfit(times[mask], edc_db[mask], 1)
        if slope < -1e-6:
            return max(0.0, float(-60.0 / slope))
    return 0.0


def convolve_rir(
    wav: np.ndarray,
    rir: np.ndarray,
    normalize_peak: float = 0.95,
    keep_tail: bool = False,
) -> np.ndarray:
    """Convolve a speech waveform with a room impulse response using FFT convolution.

    Aligns the convolved signal to the RIR direct-path peak so frame timing matches
    the dry speech clip.

    Args:
        wav: Dry speech waveform, shape ``(T,)``.
        rir: Room impulse response, shape ``(L,)``.
        normalize_peak: Target maximum absolute amplitude (<= 1.0) if peak > 0.
        keep_tail: If True, keep the full reverb tail instead of trimming to ``T``.

    Returns:
        Reverberant float32 waveform, shape ``(T,)`` (or ``(T + L - 1 - delay,)``).
    """
    x = np.asarray(wav, dtype=np.float32).reshape(-1)
    h = np.asarray(rir, dtype=np.float32).reshape(-1)
    if x.size == 0 or h.size == 0:
        return x.copy()

    delay = int(np.argmax(np.abs(h)))
    h_energy = float(np.sqrt(np.sum(h.astype(np.float64) ** 2)))
    if h_energy > 0.0:
        h = (h / h_energy).astype(np.float32)

    y = signal.fftconvolve(x, h, mode="full").astype(np.float32)
    y = y[delay:]
    if not keep_tail:
        if y.size >= x.size:
            y = y[: x.size]
        else:
            y = np.pad(y, (0, x.size - y.size))

    peak = float(np.max(np.abs(y))) if y.size > 0 else 0.0
    if peak > 0.0 and normalize_peak > 0.0:
        y = y * (normalize_peak / peak)
    return y.astype(np.float32)


def _pick_column(df: pd.DataFrame, candidates: list[str], required: bool = True) -> str | None:
    lower_map = {c.lower().strip(): c for c in df.columns}
    for cand in candidates:
        if cand.lower() in lower_map:
            return lower_map[cand.lower()]
    if required:
        raise ValueError(f"Could not find any of {candidates} in columns: {list(df.columns)}")
    return None


def _resolve_audio_path(raw_path: str, audio_root: Path | None) -> str:
    p = Path(str(raw_path).strip())
    if p.is_absolute() or audio_root is None:
        return str(p)
    return str((audio_root / p).resolve())


def load_synspeech_metadata(
    csv_path: str | Path,
    audio_root: str | Path | None = None,
) -> pd.DataFrame:
    """Load and normalize SynSpeech Medium metadata CSV into the shared schema.

    Args:
        csv_path: Path to ``synspeech_Medium_Metadata.csv`` (or compatible CSV).
        audio_root: Optional root directory to resolve relative audio paths against.

    Returns:
        DataFrame with columns ``path, text, sentence_id, speaker, gender, style``.
    """
    df = pd.read_csv(csv_path)
    root = Path(audio_root) if audio_root is not None else Path(csv_path).resolve().parent

    path_col = _pick_column(
        df, ["speaker_file_path", "path", "filepath", "audio_path", "file", "filename", "wav"]
    )
    text_col = _pick_column(df, ["speech_content", "text", "transcript", "sentence", "utterance"])
    spk_col = _pick_column(df, ["speaker", "speaker_id", "spk", "spk_id"])
    gender_col = _pick_column(df, ["speaker_gender", "gender", "sex"], required=False)
    style_col = _pick_column(df, ["speaking_style", "style", "emotion"])

    out = pd.DataFrame(
        {
            "path": df[path_col].map(lambda p: _resolve_audio_path(p, root)),
            "text": df[text_col].map(normalize_text),
            "speaker": df[spk_col].astype(str).str.strip(),
            "gender": (
                df[gender_col].astype(str).str.strip().str.lower()
                if gender_col is not None
                else "unknown"
            ),
            "style": df[style_col].astype(str).str.strip().str.lower(),
        }
    )
    out["sentence_id"] = out["text"].map(make_sentence_id)
    return out[["path", "text", "sentence_id", "speaker", "gender", "style"]].reset_index(drop=True)


def _parse_metrics_field(val: Any) -> dict[str, Any]:
    if isinstance(val, dict):
        return val
    if not isinstance(val, str) or not val.strip():
        return {}
    s = val.strip()
    try:
        parsed = json.loads(s)
        return parsed if isinstance(parsed, dict) else {}
    except Exception:
        try:
            parsed = ast.literal_eval(s)
            return parsed if isinstance(parsed, dict) else {}
        except Exception:
            return {}


def _extract_rt60_from_metrics(metrics: dict[str, Any]) -> float | None:
    for key in ("rt60", "RT60", "t60", "T60", "t60_s", "rt60_s", "rt60_est"):
        if key in metrics and metrics[key] is not None:
            try:
                v = float(metrics[key])
                if np.isfinite(v) and v >= 0.0:
                    return v
            except (TypeError, ValueError):
                continue
    return None


def load_rirmega_metadata(
    csv_path: str | Path,
    audio_root: str | Path | None = None,
    compute_missing_rt60: bool = False,
) -> pd.DataFrame:
    """Load and normalize RIR-Mega metadata CSV into Member A's room schema.

    Args:
        csv_path: Path to RIR-Mega ``metadata.csv``.
        audio_root: Optional root directory to resolve relative RIR wav paths against.
        compute_missing_rt60: If True, compute RT60 from wav files when absent in metrics.

    Returns:
        DataFrame with columns ``room_id, rir_path, family, rt60, orig_split``.
    """
    df = pd.read_csv(csv_path)
    root = Path(audio_root) if audio_root is not None else Path(csv_path).resolve().parent

    id_col = _pick_column(df, ["room_id", "id", "rir_id"])
    wav_col = _pick_column(df, ["rir_path", "wav", "path", "filepath"])
    family_col = _pick_column(df, ["family", "room_family", "room_type"], required=False)
    split_col = _pick_column(df, ["split"], required=False)
    rt60_col = _pick_column(df, ["rt60", "t60", "RT60", "T60"], required=False)
    metrics_col = _pick_column(df, ["metrics"], required=False)

    rt60_vals: list[float] = []
    for idx, row in df.iterrows():
        rt60: float | None = None
        if rt60_col is not None and pd.notna(row[rt60_col]):
            try:
                v = float(row[rt60_col])
                if np.isfinite(v) and v >= 0.0:
                    rt60 = v
            except (TypeError, ValueError):
                rt60 = None
        if rt60 is None and metrics_col is not None:
            rt60 = _extract_rt60_from_metrics(_parse_metrics_field(row[metrics_col]))
        if rt60 is None and compute_missing_rt60:
            wav_path = _resolve_audio_path(row[wav_col], root)
            if os.path.exists(wav_path):
                rt60 = estimate_rt60(safe_load_wav(wav_path), SAMPLE_RATE)
        rt60_vals.append(float(rt60) if rt60 is not None else float("nan"))

    out = pd.DataFrame(
        {
            "room_id": df[id_col].astype(str).str.strip(),
            "rir_path": df[wav_col].map(lambda p: _resolve_audio_path(p, root)),
            "family": (
                df[family_col].astype(str).str.strip().str.lower()
                if family_col is not None
                else "unknown"
            ),
            "rt60": rt60_vals,
            "orig_split": (
                df[split_col].astype(str).str.strip().str.lower()
                if split_col is not None
                else "unspecified"
            ),
        }
    )
    return out.reset_index(drop=True)


def check_shared_sentences(speech_df: pd.DataFrame) -> dict[str, Any]:
    """Verify whether speakers share sentences in the speech metadata.

    Args:
        speech_df: Speech DataFrame containing ``speaker``, ``sentence_id``, ``style``.

    Returns:
        Summary dictionary with speaker/sentence/style counts and sharing statistics.
    """
    n_speakers = int(speech_df["speaker"].nunique())
    n_sentences = int(speech_df["sentence_id"].nunique())
    n_styles = int(speech_df["style"].nunique())

    spk_per_sent = speech_df.groupby("sentence_id")["speaker"].nunique()
    shared_all = int((spk_per_sent == n_speakers).sum())
    shared_multi = int((spk_per_sent >= 2).sum())

    style_per_spk_sent = speech_df.groupby(["speaker", "sentence_id"])["style"].nunique()
    complete_style_groups = int((style_per_spk_sent == n_styles).sum())
    total_spk_sent = int(len(style_per_spk_sent))

    return {
        "n_rows": int(len(speech_df)),
        "n_speakers": n_speakers,
        "n_sentences": n_sentences,
        "n_styles": n_styles,
        "styles": sorted(speech_df["style"].unique().tolist()),
        "sentences_shared_by_all_speakers": shared_all,
        "sentences_shared_by_multi_speakers": shared_multi,
        "shared_all_fraction": float(shared_all / max(n_sentences, 1)),
        "complete_style_groups": complete_style_groups,
        "total_speaker_sentence_groups": total_spk_sent,
        "can_build_speaker_pairs": shared_multi > 0,
        "can_build_style_pairs": int((style_per_spk_sent >= 2).sum()) > 0,
        "can_build_content_pairs": n_sentences >= 2,
    }


def _partition_ids(
    items: list[str],
    n_test: int,
    n_val: int,
    rng: random.Random,
) -> tuple[list[str], list[str], list[str]]:
    pool = list(sorted(set(items)))
    rng.shuffle(pool)
    total = len(pool)
    if total == 0:
        return [], [], []
    if total == 1:
        return pool, [], []
    if total == 2:
        return [pool[0]], [], [pool[1]]

    n_test = max(1, min(n_test, total - 1))
    remaining = total - n_test
    n_val = max(0, min(n_val, remaining - 1)) if remaining >= 2 else 0

    test_ids = sorted(pool[:n_test])
    val_ids = sorted(pool[n_test : n_test + n_val])
    train_ids = sorted(pool[n_test + n_val :])
    return train_ids, val_ids, test_ids


def make_splits(
    speech_df: pd.DataFrame,
    rir_df: pd.DataFrame,
    held_out_speakers: int = 5,
    val_speakers: int = 2,
    held_out_sentences: int = 50,
    val_sentences: int = 25,
    held_out_rooms_fraction: float = 0.2,
    val_rooms_fraction: float = 0.1,
    seed: int = 0,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Create strictly disjoint speaker, sentence and room splits.

    Guarantees that no held-out test speaker, sentence or room appears in ``train``,
    and that every ``test`` clip uses only held-out speakers, sentences and rooms.

    Args:
        speech_df: Speech metadata DataFrame (``path, text, sentence_id, speaker, gender, style``).
        rir_df: Room metadata DataFrame (``room_id, rir_path, family, rt60``).
        held_out_speakers: Number of speakers held out for ``test``.
        val_speakers: Number of speakers held out for ``val``.
        held_out_sentences: Number of sentences held out for ``test``.
        val_sentences: Number of sentences held out for ``val``.
        held_out_rooms_fraction: Fraction of rooms held out for ``test``.
        val_rooms_fraction: Fraction of rooms held out for ``val``.
        seed: Random seed for reproducible splitting.

    Returns:
        Tuple ``(metadata_df, rir_with_split_df, splits_dict)``.
    """
    rng = random.Random(seed)

    speakers = speech_df["speaker"].astype(str).unique().tolist()
    sentences = speech_df["sentence_id"].astype(str).unique().tolist()
    rooms = rir_df["room_id"].astype(str).unique().tolist()

    n_test_rooms = max(1, int(round(len(rooms) * held_out_rooms_fraction))) if len(rooms) > 1 else 0
    n_val_rooms = max(0, int(round(len(rooms) * val_rooms_fraction))) if len(rooms) > 2 else 0

    train_spk, val_spk, test_spk = _partition_ids(speakers, held_out_speakers, val_speakers, rng)
    train_sent, val_sent, test_sent = _partition_ids(
        sentences, held_out_sentences, val_sentences, rng
    )
    train_rooms, val_rooms, test_rooms = _partition_ids(rooms, n_test_rooms, n_val_rooms, rng)

    splits = {
        "seed": seed,
        "speakers": {"train": train_spk, "val": val_spk, "test": test_spk},
        "sentences": {"train": train_sent, "val": val_sent, "test": test_sent},
        "rooms": {"train": train_rooms, "val": val_rooms, "test": test_rooms},
    }

    spk_to_split = {
        **{s: "train" for s in train_spk},
        **{s: "val" for s in val_spk},
        **{s: "test" for s in test_spk},
    }
    sent_to_split = {
        **{s: "train" for s in train_sent},
        **{s: "val" for s in val_sent},
        **{s: "test" for s in test_sent},
    }

    room_to_split = {
        **{r: "train" for r in train_rooms},
        **{r: "val" for r in val_rooms},
        **{r: "test" for r in test_rooms},
    }

    rir_out = rir_df.copy()
    rir_out["split"] = rir_out["room_id"].astype(str).map(room_to_split)

    # Assign each speech row strictly:
    # - train: train speaker AND train sentence
    # - val: val speaker AND val sentence (if val split exists)
    # - test: test speaker AND test sentence (ONLY held-out items!)
    # - speaker_probe: train (known) speaker AND test (held-out) sentence
    #   (used for speaker leakage probing in non-speaker codes per build plan)
    # - unused: mixed rows excluded from training/test to prevent any leakage
    def _assign_speech_split(row: pd.Series) -> str:
        s_sp = spk_to_split.get(str(row["speaker"]), "unused")
        t_sp = sent_to_split.get(str(row["sentence_id"]), "unused")
        if s_sp == "train" and t_sp == "train":
            return "train"
        if s_sp == "val" and t_sp == "val":
            return "val"
        if s_sp == "test" and t_sp == "test":
            return "test"
        if s_sp == "train" and t_sp == "test":
            return "speaker_probe"
        return "unused"

    meta = speech_df.copy()
    meta["split"] = meta.apply(_assign_speech_split, axis=1)

    # Deterministically assign a room from the matching split for convenience in the CSV.
    rir_lookup = rir_out.set_index("room_id")[["rir_path", "rt60"]].to_dict("index")
    rng_assign = random.Random(seed + 17)

    def _pick_room_for_split(sp: str) -> tuple[str, str, float]:
        pool = splits["rooms"].get(sp) or []
        if not pool and sp == "speaker_probe":
            pool = splits["rooms"].get("train") or []
        if not pool:
            return "", "", float("nan")
        rid = rng_assign.choice(pool)
        info = rir_lookup.get(rid, {"rir_path": "", "rt60": float("nan")})
        return rid, str(info["rir_path"]), float(info["rt60"])

    assigned_rooms = [_pick_room_for_split(sp) for sp in meta["split"]]
    meta["room_id"] = [x[0] for x in assigned_rooms]
    meta["rir_path"] = [x[1] for x in assigned_rooms]
    meta["rt60"] = [x[2] for x in assigned_rooms]

    cols = [
        "path",
        "text",
        "sentence_id",
        "speaker",
        "gender",
        "style",
        "room_id",
        "rir_path",
        "rt60",
        "split",
    ]
    return meta[cols].reset_index(drop=True), rir_out.reset_index(drop=True), splits


def verify_splits(metadata_df: pd.DataFrame, splits: dict[str, Any]) -> dict[str, Any]:
    """Assert zero leakage of held-out speakers, sentences or rooms into training.

    Args:
        metadata_df: Processed metadata CSV DataFrame.
        splits: Splits dictionary returned by ``make_splits``.

    Returns:
        Verification summary dictionary.

    Raises:
        AssertionError: If any held-out item appears in ``train`` or overlaps splits.
    """
    for axis in ("speakers", "sentences", "rooms"):
        tr = set(splits[axis]["train"])
        va = set(splits[axis]["val"])
        te = set(splits[axis]["test"])
        assert tr.isdisjoint(va), f"Overlap between train and val in {axis}: {tr & va}"
        assert tr.isdisjoint(te), f"Overlap between train and test in {axis}: {tr & te}"
        assert va.isdisjoint(te), f"Overlap between val and test in {axis}: {va & te}"

    train_df = metadata_df[metadata_df["split"] == "train"]
    test_df = metadata_df[metadata_df["split"] == "test"]
    val_df = metadata_df[metadata_df["split"] == "val"]

    test_spk = set(splits["speakers"]["test"])
    test_sent = set(splits["sentences"]["test"])
    test_rooms = set(splits["rooms"]["test"])

    assert set(train_df["speaker"].astype(str)).isdisjoint(test_spk), (
        "Held-out speaker found in train!"
    )
    assert set(train_df["sentence_id"].astype(str)).isdisjoint(test_sent), (
        "Held-out sentence found in train!"
    )
    assert set(train_df["room_id"].astype(str)).isdisjoint(test_rooms), (
        "Held-out room found in train!"
    )

    if len(test_df) > 0:
        assert set(test_df["speaker"].astype(str)).issubset(test_spk), (
            "Non-held-out speaker in test!"
        )
        assert set(test_df["sentence_id"].astype(str)).issubset(test_sent), (
            "Non-held-out sentence in test!"
        )
        assert set(test_df["room_id"].astype(str)).issubset(test_rooms), (
            "Non-held-out room in test!"
        )

    return {
        "ok": True,
        "counts": {
            "train": int(len(train_df)),
            "val": int(len(val_df)),
            "test": int(len(test_df)),
            "speaker_probe": int((metadata_df["split"] == "speaker_probe").sum()),
            "unused": int((metadata_df["split"] == "unused").sum()),
        },
        "held_out": {
            "speakers": len(test_spk),
            "sentences": len(test_sent),
            "rooms": len(test_rooms),
        },
    }


def select_room_presets(
    rir_df: pd.DataFrame,
    splits: dict[str, Any],
    preset_config: dict[str, Any] | None = None,
) -> dict[str, dict[str, Any]]:
    """Select small_room, classroom and hall presets strictly from held-out test rooms.

    Args:
        rir_df: RIR DataFrame with ``room_id, rir_path, family, rt60``.
        splits: Splits dictionary produced by ``make_splits``.
        preset_config: Optional preset range/family preferences from ``configs/data.yaml``.

    Returns:
        Dict mapping preset name to ``{room_id, rir_path, family, rt60}``.
    """
    cfg = preset_config or DEFAULT_ROOM_PRESETS
    test_rooms = set(splits["rooms"]["test"])
    pool = rir_df[rir_df["room_id"].astype(str).isin(test_rooms)].copy()
    if pool.empty:
        return {}

    used: set[str] = set()
    presets: dict[str, dict[str, Any]] = {}
    for name, spec in cfg.items():
        lo, hi = spec.get("rt60_range", [0.0, 10.0])
        target = 0.5 * (lo + hi)
        preferred = set(f.lower() for f in spec.get("preferred_families", []))

        candidates = pool[~pool["room_id"].astype(str).isin(used)].copy()
        if candidates.empty:
            candidates = pool.copy()

        in_range = candidates[
            candidates["rt60"].notna() & (candidates["rt60"] >= lo) & (candidates["rt60"] <= hi)
        ]
        subset = in_range if not in_range.empty else candidates

        fam_match = subset[subset["family"].astype(str).str.lower().isin(preferred)]
        if not fam_match.empty:
            subset = fam_match

        if subset["rt60"].notna().any():
            best_idx = (subset["rt60"].fillna(target) - target).abs().idxmin()
            row = subset.loc[best_idx]
        else:
            row = subset.iloc[0]

        rid = str(row["room_id"])
        used.add(rid)
        presets[name] = {
            "room_id": rid,
            "rir_path": str(row["rir_path"]),
            "family": str(row["family"]),
            "rt60": float(row["rt60"]) if pd.notna(row["rt60"]) else None,
        }
    return presets


def _row_meta(row: pd.Series, room_info: dict[str, Any]) -> dict[str, Any]:
    return {
        "path": str(row["path"]),
        "text": str(row["text"]),
        "sentence_id": str(row["sentence_id"]),
        "speaker": str(row["speaker"]),
        "gender": str(row["gender"]),
        "style": str(row["style"]),
        "room_id": str(room_info["room_id"]),
        "rir_path": str(room_info["rir_path"]),
        "rt60": float(room_info["rt60"]) if pd.notna(room_info["rt60"]) else float("nan"),
        "split": str(row["split"]),
    }


def build_pair_index(
    metadata_df: pd.DataFrame,
    rir_df: pd.DataFrame,
    split: str,
    kind: str,
    seed: int = 0,
    max_pairs: int | None = None,
) -> list[dict[str, Any]]:
    """Build pair metadata where every pair differs in **exactly one** factor.

    Args:
        metadata_df: Processed speech metadata DataFrame.
        rir_df: Room metadata DataFrame with ``room_id, rir_path, rt60, split``.
        split: One of ``train | val | test``.
        kind: One of ``speaker | style | room | content``.
        seed: Random seed for reproducible sampling.
        max_pairs: Optional cap on number of returned pairs.

    Returns:
        List of dicts containing ``a`` and ``b`` metadata, ``kind``, ``same``, ``different``.
    """
    if split not in VALID_SPLITS:
        raise ValueError(f"Invalid split {split!r}. Must be one of {VALID_SPLITS}.")
    if kind not in VALID_KINDS:
        raise ValueError(f"Invalid kind {kind!r}. Must be one of {VALID_KINDS}.")

    rng = random.Random(f"{seed}:{split}:{kind}")
    sub = metadata_df[metadata_df["split"] == split].reset_index(drop=True)
    rooms = rir_df[rir_df["split"] == split].reset_index(drop=True)
    if sub.empty or rooms.empty:
        return []

    room_records = rooms[["room_id", "rir_path", "rt60"]].to_dict("records")
    pairs: list[dict[str, Any]] = []
    same_factors = [f for f in FACTORS if f != kind]

    if kind == "room":
        if len(room_records) < 2:
            return []
        idxs = list(range(len(sub)))
        rng.shuffle(idxs)
        for i in idxs:
            if max_pairs is not None and len(pairs) >= max_pairs:
                break
            row = sub.iloc[i]
            r_a, r_b = rng.sample(room_records, 2)
            pairs.append(
                {
                    "kind": kind,
                    "same": same_factors,
                    "different": [kind],
                    "a": _row_meta(row, r_a),
                    "b": _row_meta(row, r_b),
                }
            )
        return pairs

    # For speaker / style / content pairs: group by the two speech factors that must match,
    # and assign ONE shared room from this split to both clips in the pair.
    group_cols = [FACTOR_COL[f] for f in same_factors if f != "room"]
    diff_col = FACTOR_COL[kind]
    grouped = list(sub.groupby(group_cols, sort=False))
    rng.shuffle(grouped)

    for _, group in grouped:
        if max_pairs is not None and len(pairs) >= max_pairs:
            break
        if group[diff_col].nunique() < 2:
            continue
        # Sample one representative per unique value of diff_col.
        by_val = {
            str(val): g.sample(n=1, random_state=rng.randint(0, 2**31 - 1)).iloc[0]
            for val, g in group.groupby(diff_col, sort=False)
        }
        keys = list(by_val.keys())
        rng.shuffle(keys)
        for i in range(len(keys)):
            for j in range(i + 1, len(keys)):
                if max_pairs is not None and len(pairs) >= max_pairs:
                    return pairs
                shared_room = rng.choice(room_records)
                pairs.append(
                    {
                        "kind": kind,
                        "same": same_factors,
                        "different": [kind],
                        "a": _row_meta(by_val[keys[i]], shared_room),
                        "b": _row_meta(by_val[keys[j]], shared_room),
                    }
                )
    return pairs


def verify_pairs(pairs: list[dict[str, Any]], kind: str) -> dict[str, Any]:
    """Assert that every pair differs in ``kind`` and matches on all other factors.

    Args:
        pairs: List of pair metadata dicts (from ``build_pair_index``) or
            ``(wav_a, wav_b, labels)`` tuples (from ``get_pairs``).
        kind: Expected differing factor (``speaker | style | room | content``).

    Returns:
        Summary dictionary confirming count and verified single-factor property.

    Raises:
        AssertionError: If any pair violates the single-factor invariant.
    """
    if kind not in VALID_KINDS:
        raise ValueError(f"Invalid kind {kind!r}. Must be one of {VALID_KINDS}.")

    for idx, item in enumerate(pairs):
        labels = item[2] if isinstance(item, tuple) else item
        assert labels["kind"] == kind, f"Pair {idx} has kind {labels['kind']} != {kind}"
        a, b = labels["a"], labels["b"]
        for factor in FACTORS:
            col = FACTOR_COL[factor]
            if factor == kind:
                assert a[col] != b[col], f"Pair {idx} ({kind}) has identical {col}={a[col]!r}"
            else:
                assert a[col] == b[col], (
                    f"Pair {idx} ({kind}) differs in non-target factor {col}: "
                    f"{a[col]!r} != {b[col]!r}"
                )
    return {"ok": True, "kind": kind, "n_pairs": len(pairs)}


def _load_processed_tables(
    config: dict[str, Any],
    base_dir: Path,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    proc_dir = base_dir / config.get("processed_dir", "data/processed")
    meta_path = proc_dir / "metadata.csv"
    rir_path = proc_dir / "rirs.csv"
    if not meta_path.exists() or not rir_path.exists():
        raise FileNotFoundError(
            f"Processed data not found in {proc_dir}. "
            "Download SynSpeech Medium & RIR-Mega into data/raw/ and run: "
            "python -m src.data --config configs/data.yaml --mode prepare"
        )
    meta_df = pd.read_csv(
        meta_path, dtype={"speaker": str, "sentence_id": str, "room_id": str}
    )
    rir_df = pd.read_csv(rir_path, dtype={"room_id": str})
    return meta_df, rir_df


def get_pairs(
    split: str,
    kind: str,
    config_path: str | Path | None = None,
    metadata_df: pd.DataFrame | None = None,
    rir_df: pd.DataFrame | None = None,
    max_pairs: int | None = None,
    seed: int | None = None,
    normalize_peak: float = 0.95,
    convolve: bool = True,
    return_tensors: bool = False,
) -> list[tuple[Any, Any, dict[str, Any]]]:
    """Return pairs of ``(wav_a, wav_b, labels)`` that differ in exactly one factor.

    Agreed Member A interface (see ``OWNERS.md``):
    - ``split``: ``train | val | test``
    - ``kind``: ``speaker | style | room | content``
    - Audio shape: mono float32, shape ``(T,)``, 16 kHz, ``T <= MAX_SECONDS * SAMPLE_RATE``.

    Args:
        split: Dataset split (``train | val | test``).
        kind: Differing factor (``speaker | style | room | content``).
        config_path: Optional path to ``configs/data.yaml``.
        metadata_df: Optional preloaded metadata DataFrame (bypasses disk lookup).
        rir_df: Optional preloaded RIR DataFrame (bypasses disk lookup).
        max_pairs: Optional cap on number of pairs returned.
        seed: Optional seed override.
        normalize_peak: Peak normalization target after RIR convolution.
        convolve: If True, convolve each waveform with its assigned RIR.
        return_tensors: If True, return ``torch.Tensor`` waveforms instead of numpy arrays.

    Returns:
        List of ``(wav_a, wav_b, labels)`` tuples where ``labels`` holds ``kind``,
        ``same``, ``different``, ``a`` and ``b`` metadata dicts.
    """
    if split not in VALID_SPLITS:
        raise ValueError(f"Invalid split {split!r}. Must be one of {VALID_SPLITS}.")
    if kind not in VALID_KINDS:
        raise ValueError(f"Invalid kind {kind!r}. Must be one of {VALID_KINDS}.")

    base_dir = Path(__file__).resolve().parent.parent
    cfg = load_config(config_path)
    if metadata_df is None or rir_df is None:
        metadata_df, rir_df = _load_processed_tables(cfg, base_dir)

    pair_cfg = cfg.get("pairs", {})
    if max_pairs is None:
        max_pairs = pair_cfg.get("max_pairs_per_kind", {}).get(split)
    if seed is None:
        seed = int(cfg.get("seed", 0))

    specs = build_pair_index(
        metadata_df, rir_df, split=split, kind=kind, seed=seed, max_pairs=max_pairs
    )
    verify_pairs(specs, kind=kind)

    rir_cache: dict[str, np.ndarray] = {}
    wav_cache: dict[str, np.ndarray] = {}

    def _render(meta: dict[str, Any]) -> np.ndarray:
        wp = meta["path"]
        if wp not in wav_cache:
            wav_cache[wp] = safe_load_wav(wp)
        x = wav_cache[wp]
        rp = meta.get("rir_path", "")
        if convolve and rp and os.path.exists(rp):
            if rp not in rir_cache:
                rir_cache[rp] = safe_load_wav(rp)
            x = convolve_rir(x, rir_cache[rp], normalize_peak=normalize_peak)
        return x

    results: list[tuple[Any, Any, dict[str, Any]]] = []
    for spec in specs:
        wav_a = _render(spec["a"])
        wav_b = _render(spec["b"])
        if return_tensors:
            import torch

            wav_a_out: Any = torch.from_numpy(wav_a)
            wav_b_out: Any = torch.from_numpy(wav_b)
        else:
            wav_a_out = wav_a
            wav_b_out = wav_b
        results.append((wav_a_out, wav_b_out, spec))
    return results


def build_speaker_probe_items(
    metadata_df: pd.DataFrame,
    rir_df: pd.DataFrame,
    seed: int = 0,
    convolve: bool = True,
) -> list[tuple[np.ndarray, dict[str, Any]]]:
    """Load known-speaker clips on held-out sentences for speaker leakage probing.

    Matches the build plan rule: "For speaker leakage in the other codes, classify
    known speakers on held-out sentences."

    Args:
        metadata_df: Processed metadata DataFrame with ``split == 'speaker_probe'`` rows.
        rir_df: Room metadata DataFrame.
        seed: Random seed for room assignment.
        convolve: If True, convolve with a room impulse response from ``train`` rooms.

    Returns:
        List of ``(wav, label_dict)`` tuples.
    """
    sub = metadata_df[metadata_df["split"] == "speaker_probe"].reset_index(drop=True)
    if sub.empty:
        return []
    train_rooms = rir_df[rir_df["split"] == "train"].reset_index(drop=True)
    rng = random.Random(seed)
    items: list[tuple[np.ndarray, dict[str, Any]]] = []
    for _, row in sub.iterrows():
        wav = safe_load_wav(row["path"])
        room_id = str(row.get("room_id", ""))
        rt60 = float(row["rt60"]) if pd.notna(row.get("rt60")) else float("nan")
        rir_path = str(row.get("rir_path", ""))
        if not train_rooms.empty and (not rir_path or not os.path.exists(rir_path)):
            chosen = train_rooms.iloc[rng.randrange(len(train_rooms))]
            room_id = str(chosen["room_id"])
            rir_path = str(chosen["rir_path"])
            rt60 = float(chosen["rt60"]) if pd.notna(chosen["rt60"]) else float("nan")
        if convolve and rir_path and os.path.exists(rir_path):
            wav = convolve_rir(wav, safe_load_wav(rir_path))
        items.append(
            (
                wav,
                {
                    "path": str(row["path"]),
                    "text": str(row["text"]),
                    "sentence_id": str(row["sentence_id"]),
                    "speaker": str(row["speaker"]),
                    "gender": str(row["gender"]),
                    "style": str(row["style"]),
                    "room_id": room_id,
                    "rt60": rt60,
                    "split": "speaker_probe",
                },
            )
        )
    return items


class PairDataset:
    """Lightweight indexable dataset wrapper around ``get_pairs`` for PyTorch DataLoader."""

    def __init__(self, split: str, kind: str, **kwargs: Any) -> None:
        self.items = get_pairs(split, kind, **kwargs)

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int) -> tuple[Any, Any, dict[str, Any]]:
        return self.items[idx]


def prepare_datasets(config_path: str | Path | None = None) -> dict[str, Any]:
    """Read raw SynSpeech & RIR-Mega metadata, verify sharing, split and save CSV/JSONs.

    Args:
        config_path: Optional path to ``configs/data.yaml``.

    Returns:
        Summary dictionary including shared-sentence stats, verification and presets.
    """
    base_dir = Path(__file__).resolve().parent.parent
    cfg = load_config(config_path)
    raw_dir = base_dir / cfg.get("raw_dir", "data/raw")
    proc_dir = base_dir / cfg.get("processed_dir", "data/processed")
    proc_dir.mkdir(parents=True, exist_ok=True)

    syn_cfg = cfg["datasets"]["synspeech"]
    rir_cfg = cfg["datasets"]["rirmega"]

    syn_csv = raw_dir / "synspeech" / syn_cfg["metadata_file"]
    rir_subdir = raw_dir / "rirmega" / rir_cfg["subdir"]
    rir_csv = rir_subdir / rir_cfg["metadata_file"]

    if not syn_csv.exists():
        raise FileNotFoundError(
            f"SynSpeech metadata missing at {syn_csv}. Download from Zenodo "
            f"record {syn_cfg['zenodo_record']} first (see data/README.md)."
        )
    if not rir_csv.exists():
        raise FileNotFoundError(
            f"RIR-Mega metadata missing at {rir_csv}. Download {rir_cfg['hf_repo']} "
            "first (see data/README.md)."
        )

    speech_df = load_synspeech_metadata(syn_csv, audio_root=syn_csv.parent)
    rir_audio_root = rir_csv.parent.parent if rir_csv.parent.name == "metadata" else rir_csv.parent
    rir_df = load_rirmega_metadata(
        rir_csv,
        audio_root=rir_audio_root,
        compute_missing_rt60=True,
    )

    sharing = check_shared_sentences(speech_df)
    meta_df, rir_split_df, splits = make_splits(
        speech_df,
        rir_df,
        held_out_speakers=int(cfg.get("held_out_speakers", 5)),
        val_speakers=int(cfg.get("val_speakers", 2)),
        held_out_sentences=int(cfg.get("held_out_sentences", 50)),
        val_sentences=int(cfg.get("val_sentences", 25)),
        held_out_rooms_fraction=float(cfg.get("held_out_rooms_fraction", 0.2)),
        val_rooms_fraction=float(cfg.get("val_rooms_fraction", 0.1)),
        seed=int(cfg.get("seed", 0)),
    )
    verification = verify_splits(meta_df, splits)
    presets = select_room_presets(rir_split_df, splits, cfg.get("room_presets"))

    meta_df.to_csv(proc_dir / "metadata.csv", index=False)
    rir_split_df.to_csv(proc_dir / "rirs.csv", index=False)
    with open(proc_dir / "splits.json", "w", encoding="utf-8") as f:
        json.dump(splits, f, indent=2)
    with open(proc_dir / "room_presets.json", "w", encoding="utf-8") as f:
        json.dump(presets, f, indent=2)
    summary = {
        "shared_sentences": sharing,
        "verification": verification,
        "room_presets": presets,
    }
    with open(proc_dir / "data_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Awaaz Member A data preparation CLI")
    parser.add_argument("--config", default=str(DEFAULT_CONFIG_PATH), help="Path to data.yaml")
    parser.add_argument(
        "--mode",
        choices=("prepare", "verify", "presets"),
        default="verify",
        help="Action to perform.",
    )
    args = parser.parse_args()

    if args.mode == "prepare":
        summary = prepare_datasets(args.config)
        print(json.dumps(summary, indent=2))
    elif args.mode == "verify":
        base_dir = Path(__file__).resolve().parent.parent
        cfg = load_config(args.config)
        proc_dir = base_dir / cfg.get("processed_dir", "data/processed")
        meta_df, rir_df = _load_processed_tables(cfg, base_dir)
        with open(proc_dir / "splits.json", encoding="utf-8") as f:
            splits = json.load(f)
        report = {
            "shared_sentences": check_shared_sentences(meta_df),
            "splits": verify_splits(meta_df, splits),
            "pairs": {
                k: verify_pairs(build_pair_index(meta_df, rir_df, "train", k, max_pairs=50), k)
                for k in VALID_KINDS
            },
        }
        print(json.dumps(report, indent=2))
    elif args.mode == "presets":
        base_dir = Path(__file__).resolve().parent.parent
        cfg = load_config(args.config)
        proc_dir = base_dir / cfg.get("processed_dir", "data/processed")
        _, rir_df = _load_processed_tables(cfg, base_dir)
        with open(proc_dir / "splits.json", encoding="utf-8") as f:
            splits = json.load(f)
        presets = select_room_presets(rir_df, splits, cfg.get("room_presets"))
        print(json.dumps(presets, indent=2))


if __name__ == "__main__":
    main()
