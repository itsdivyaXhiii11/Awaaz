"""Functions the app calls. Combines audio.py with B's encode and decode."""
# Owner: C
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
import yaml

from src.audio import SAMPLE_RATE, load_wav, mel, mel_to_figure, vocode
from src.model import decode, encode, greedy_decode, ids_to_text

APP_DIR = Path(__file__).resolve().parent.parent
FACTORS = ("content", "speaker", "style", "room")

# The web UI mockups use friendly room names; map them onto A's preset keys.
ROOM_ALIASES = {
    "small room": "small_room",
    "small_room": "small_room",
    "recording studio": "small_room",
    "bathroom": "small_room",
    "outdoor": "small_room",
    "classroom": "classroom",
    "custom space": "classroom",
    "hall": "hall",
    "concert hall": "hall",
}


def _load_app_cfg():
    path = APP_DIR / "configs" / "app.yaml"
    if path.exists():
        with open(path, encoding="utf-8") as f:
            return yaml.safe_load(f) or {}
    return {}


def room_presets():
    """Preset names offered by the Gradio app (from configs/app.yaml)."""
    cfg = _load_app_cfg()
    return list(cfg.get("room_presets", ["small room", "classroom", "hall"]))


def checkpoint_info():
    """Path and availability of the checkpoint `encode`/`decode` will use."""
    from src import model as _model

    path = _model._resolve_checkpoint()
    return {"path": path, "loaded": bool(path and Path(path).exists())}


def _as_wav(clip):
    if isinstance(clip, torch.Tensor):
        return clip.detach().float().reshape(-1)
    return load_wav(clip).float().reshape(-1)


# -- acoustic estimates used by Analyse -------------------------------------


def _pitch_track(wav, sr=SAMPLE_RATE, frame=400, hop=160, fmin=60.0, fmax=400.0):
    """Autocorrelation F0 (Hz) on voiced 25 ms frames; empty array if unvoiced."""
    x = wav.detach().cpu().numpy().astype(np.float32)
    if x.size < frame:
        return np.zeros(0, dtype=np.float32)
    global_rms = float(np.sqrt(np.mean(x**2) + 1e-12))
    gate = max(0.005, 0.25 * global_rms)
    lag_min = max(1, int(sr / fmax))
    lag_max = min(frame - 1, int(sr / fmin))
    f0s = []
    for start in range(0, x.size - frame + 1, hop):
        seg = x[start : start + frame]
        seg = seg - seg.mean()
        if float(np.sqrt(np.mean(seg**2))) < gate:
            continue
        ac = np.correlate(seg, seg, mode="full")[frame - 1 :]
        if ac[0] <= 0:
            continue
        ac = ac / ac[0]
        window = ac[lag_min : lag_max + 1]
        if window.size == 0:
            continue
        best = int(np.argmax(window))
        if window[best] > 0.45:
            f0s.append(sr / (lag_min + best))
    return np.asarray(f0s, dtype=np.float32)


def _estimate_rt60(wav, sr=SAMPLE_RATE, frame=400, hop=160, decay_frames=12):
    """Blind RT60 estimate (s) from the decay slope of envelope peaks, or None.

    Looks for local maxima of the 25 ms RMS envelope followed by a >= 6 dB fall
    over ~120 ms, fits the decay slope in dB/s and reports 60 dB / slope. Speech
    pauses are short, so treat this as a rough acoustic cue, not a measurement.
    """
    x = wav.detach().cpu().numpy().astype(np.float32)
    if x.size < frame + decay_frames * hop:
        return None
    n_frames = 1 + (x.size - frame) // hop
    idx = np.arange(n_frames)[:, None] * hop + np.arange(frame)[None, :]
    rms = np.sqrt(np.mean(x[idx] ** 2, axis=1) + 1e-12)
    env_db = 20.0 * np.log10(rms + 1e-8)
    t = np.arange(decay_frames) * (hop / sr)
    estimates = []
    for i in range(0, n_frames - decay_frames):
        if i > 0 and env_db[i] < env_db[i - 1]:
            continue
        if env_db[i] < env_db[i + 1]:
            continue
        seg = env_db[i : i + decay_frames]
        if seg[0] - seg[-1] < 6.0:
            continue
        slope = float(np.polyfit(t, seg, 1)[0])
        if slope < -5.0:
            estimates.append(-60.0 / slope)
    if not estimates:
        return None
    return round(float(np.clip(np.median(estimates), 0.05, 3.0)), 3)


def _style_estimate(f0_track, duration_sec):
    """Rough style cue from voicing and F0 variability (whispering/sad/friendly/default)."""
    frames_per_10ms = max(1.0, duration_sec / 0.01)
    voiced_fraction = f0_track.size / frames_per_10ms
    if voiced_fraction < 0.30:
        return "whispering"
    mean_f0 = float(np.mean(f0_track))
    if mean_f0 <= 0:
        return "default"
    f0_cv = float(np.std(f0_track) / mean_f0)
    if f0_cv < 0.06:
        return "sad"
    if f0_cv > 0.14:
        return "friendly"
    return "default"


def analyse(wav):
    """Transcript, gender, style, RT60 and spectrogram for a clip.

    The transcript is decoded from the model's content head (greedy CTC). Gender,
    style and RT60 are acoustic estimates from pitch/prosody/envelope because the
    checkpoint has no calibrated classifiers for them; the evaluation pipeline
    reports the trained probes that can replace them later.
    """
    audio = _as_wav(wav)
    m = mel(audio)
    fig = mel_to_figure(m, "Input Spectrogram")
    codes = encode(audio, return_logits=True)

    logits = codes.get("content_logits")
    if logits is not None:
        transcript = ids_to_text(greedy_decode(logits)).strip()
    elif "content" in codes:
        transcript = ids_to_text(codes["content"]).strip()
    else:
        transcript = ""

    f0 = _pitch_track(audio)
    median_f0 = float(np.median(f0)) if f0.size else None
    if median_f0 is None:
        gender = "unknown"
    else:
        gender = "female" if median_f0 >= 165.0 else "male"
    style = _style_estimate(f0, audio.numel() / SAMPLE_RATE)
    rt60 = _estimate_rt60(audio)

    ckpt = checkpoint_info()
    if ckpt["loaded"]:
        warning = ""
    else:
        where = f" at {ckpt['path']}" if ckpt["path"] else ""
        warning = (
            f"No trained checkpoint found{where}; transcript and codes come from "
            "untrained heads. Train a model and place ckpt/latest.pt or set "
            "AWAZ_CHECKPOINT."
        )
    info = {
        "transcript": transcript or "(no speech decoded)",
        "gender": gender,
        "style": style,
        "rt60_sec": rt60,
        "f0_hz": None if median_f0 is None else round(median_f0, 1),
        "checkpoint": ckpt,
        "warning": warning,
    }
    return info, fig


# -- Swap Lab ----------------------------------------------------------------


def _blend(base, donor, alpha):
    """Interpolate one code: linear for continuous vectors, nearest for tokens."""
    a = float(np.clip(alpha, 0.0, 1.0))
    if not torch.is_tensor(base) or not base.is_floating_point():
        return donor if a >= 0.5 else base
    return (1.0 - a) * base.float() + a * donor.float()


def swap(codes_a, codes_b, factor: str, alpha: float = 1.0):
    """Take `factor` (content | speaker | style | room) from B, keep the rest from A.

    Continuous codes (speaker, style, room) are linearly interpolated by `alpha`
    between A's code (0.0) and B's code (1.0). Content is a discrete token
    sequence, so it switches to B at alpha >= 0.5. Returns a waveform (numpy).
    """
    factor = str(factor).strip().lower()
    if factor not in FACTORS:
        raise ValueError(f"factor must be one of {FACTORS}, got {factor!r}")
    if factor not in codes_b:
        raise KeyError(f"codes_b has no {factor!r} code")
    if factor not in codes_a:
        raise KeyError(f"codes_a has no {factor!r} code")
    merged = {key: codes_a[key] for key in FACTORS if key in codes_a}
    merged[factor] = _blend(codes_a[factor], codes_b[factor], alpha)
    return vocode(decode(merged))


def swap_clips(clip_a, clip_b, factor: str, alpha: float = 1.0):
    """Put clip B's speaker/style/room (blended by alpha) into clip A's audio."""
    factor = str(factor).strip().lower()
    if clip_b is None:
        raise ValueError("Clip B is required: upload or record the donor clip.")
    wav_a = _as_wav(clip_a)
    wav_b = _as_wav(clip_b)
    fig_before = mel_to_figure(mel(wav_a), f"Before ({factor} swap)")
    codes_a = encode(wav_a)
    codes_b = encode(wav_b)
    out_wav = np.asarray(swap(codes_a, codes_b, factor, alpha), dtype=np.float32).reshape(-1)
    fig_after = mel_to_figure(
        mel(torch.from_numpy(out_wav)), f"After ({factor}, alpha={float(alpha):.2f})"
    )
    return (SAMPLE_RATE, out_wav), fig_before, fig_after


# -- Room Changer ------------------------------------------------------------


def _preset_key(preset: str) -> str:
    key = ROOM_ALIASES.get(str(preset).strip().lower())
    if key is None:
        names = ", ".join(sorted(set(ROOM_ALIASES.values())))
        raise ValueError(f"Unknown room preset {preset!r}; expected one of {names}")
    return key


def _find_rir(info: dict):
    """Locate a preset's RIR wav: use stored path, else search data/raw/rirmega."""
    stored = info.get("rir_path")
    if stored:
        path = Path(str(stored))
        if path.exists():
            return path
    room_id = info.get("room_id")
    raw_root = APP_DIR / "data" / "raw"
    if room_id and raw_root.exists():
        matches = sorted(raw_root.rglob(f"{room_id}.wav"))
        if matches:
            return matches[0]
    return None


def _preset_info(preset: str):
    key = _preset_key(preset)
    path = APP_DIR / "data" / "processed" / "room_presets.json"
    if not path.exists():
        raise RuntimeError(
            "data/processed/room_presets.json is missing. Download the data and run "
            "`python -m src.data --config configs/data.yaml --mode prepare` first."
        )
    with open(path, encoding="utf-8") as f:
        presets = json.load(f) or {}
    info = presets.get(key)
    if not info:
        raise RuntimeError(f"Room preset {key!r} is not in {path}.")
    rir_path = _find_rir(info)
    if rir_path is None:
        raise RuntimeError(
            f"RIR wav for preset {key!r} ({info.get('room_id')}) was not found under "
            "data/raw/rirmega. Re-run data preparation or check your raw data."
        )
    return key, info, rir_path


def _convolve_rir(wav: np.ndarray, rir: np.ndarray, normalize_peak: float = 0.95) -> np.ndarray:
    """FFT-convolve dry speech with an RIR, aligned to the direct-path peak (matches A)."""
    x = np.asarray(wav, dtype=np.float32).reshape(-1)
    h = np.asarray(rir, dtype=np.float32).reshape(-1)
    if x.size == 0 or h.size == 0:
        return x.copy()
    delay = int(np.argmax(np.abs(h)))
    energy = float(np.sqrt(np.sum(h.astype(np.float64) ** 2)))
    if energy > 0.0:
        h = (h / energy).astype(np.float32)
    full = x.size + h.size - 1
    size = 1 << int(np.ceil(np.log2(full)))
    y = np.fft.irfft(np.fft.rfft(x, size) * np.fft.rfft(h, size), size)[:full].astype(np.float32)
    y = y[delay:]
    if y.size >= x.size:
        y = y[: x.size]
    else:
        y = np.pad(y, (0, x.size - y.size))
    peak = float(np.max(np.abs(y))) if y.size else 0.0
    if peak > 0.0 and normalize_peak > 0.0:
        y = y * (normalize_peak / peak)
    return y.astype(np.float32)


def change_room(clip, preset: str):
    """Re-record a clip through the held-out RIR selected for a room preset."""
    key, info, rir_path = _preset_info(preset)
    wav = _as_wav(clip)
    rir = _as_wav(str(rir_path))
    out = _convolve_rir(wav.cpu().numpy(), rir.cpu().numpy())
    return (SAMPLE_RATE, out)


def room_preset_details(preset: str) -> dict:
    """Name, preset key, room id and RT60 behind a Room Changer choice."""
    key, info, _rir_path = _preset_info(preset)
    return {
        "preset": str(preset),
        "key": key,
        "room_id": info.get("room_id"),
        "rt60": info.get("rt60"),
        "family": info.get("family"),
    }


# -- Results (read-only view of A's results/ artifacts) ----------------------


def _results_dir(results_dir=None):
    return Path(results_dir) if results_dir is not None else APP_DIR / "results"


def list_result_runs(results_dir=None):
    """Names of evaluated runs, from results/<run>_report.json files."""
    root = _results_dir(results_dir)
    if not root.is_dir():
        return []
    return sorted(p.name[: -len("_report.json")] for p in root.glob("*_report.json"))


def load_results_report(run: str, results_dir=None):
    """Load results/<run>_report.json, or None when the run has not been evaluated."""
    path = _results_dir(results_dir) / f"{run}_report.json"
    if not path.exists():
        return None
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def _fmt_cell(value):
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return f"{value:.3f}" if np.isfinite(value) else "nan"
    return str(value)


def results_view(run=None, results_dir=None):
    """(runs, rows, summary) for the Results tab and /api/results.

    rows is the leakage matrix (codes x probes) of the chosen run; summary lists
    the headline metrics and comparison artifacts when present.
    """
    root = _results_dir(results_dir)
    runs = list_result_runs(root)
    if not runs:
        return (
            [],
            [["No evaluation results yet", "-", "-", "-", "-"]],
            "No results/<run>_report.json found. After training, run "
            "`python -m src.eval --config configs/data.yaml --mode eval --prefix final` "
            "and reload the app.",
        )
    if run not in runs:
        run = "final" if "final" in runs else runs[-1]
    report = load_results_report(run, root) or {}
    matrix = (report.get("probes") or {}).get("matrix") or {}
    factors = ["content", "speaker", "style", "room"]
    rows = []
    for code in factors:
        if code not in matrix:
            continue
        row = matrix[code]
        rows.append([code] + [_fmt_cell(row.get(f, "-")) for f in factors])
    if not rows:
        rows = [[run, "-", "-", "-", "-"]]

    lines = [f"Run: {run} (split={report.get('split', '?')}, n_clips={report.get('n_clips', '?')})"]
    eer = report.get("speaker_eer") or {}
    if isinstance(eer, dict) and "eer" in eer:
        lines.append(f"Speaker EER: {_fmt_cell(eer['eer'])}")
    quality = report.get("audio_quality") or {}
    if isinstance(quality, dict) and quality:
        parts = [
            f"{key}={_fmt_cell(val)}"
            for key, val in quality.items()
            if isinstance(val, (int, float)) and not isinstance(val, bool)
        ]
        if parts:
            lines.append("Audio quality: " + ", ".join(parts))
    checks = ((report.get("probes") or {}).get("checks") or {})
    if isinstance(checks, dict) and checks:
        parts = [f"{key}={val}" for key, val in checks.items()]
        lines.append("Probe checks: " + ", ".join(parts))
    lines.append(
        "Known limits: content is frame-aligned, so speaking rate/timing can still carry "
        "style cues; room presets come from held-out test RIRs; the encoder is frozen."
    )
    cmp_md = root / "comparison_summary.md"
    if cmp_md.exists():
        lines.append("")
        lines.append(cmp_md.read_text(encoding="utf-8").strip())
    return runs, rows, "\n".join(lines)


def results_payload(results_dir=None):
    """JSON-ready results for the web UI: runs, reports and comparison summary."""
    root = _results_dir(results_dir)
    runs = list_result_runs(root)
    reports = {run: load_results_report(run, root) for run in runs}
    comparison = None
    cmp_json = root / "comparison_summary.json"
    if cmp_json.exists():
        with open(cmp_json, encoding="utf-8") as f:
            comparison = json.load(f)
    cmp_md = root / "comparison_summary.md"
    return {
        "runs": runs,
        "reports": reports,
        "comparison": comparison,
        "comparison_markdown": cmp_md.read_text(encoding="utf-8") if cmp_md.exists() else None,
    }
