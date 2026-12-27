# Owner: C
"""Audio input/output and vocoder. Shared constants live here; other modules import them."""

from pathlib import Path
from typing import Tuple, Union

import matplotlib.pyplot as plt
import numpy as np
import soundfile as sf
import torch
import torchaudio
import yaml

SAMPLE_RATE = 16000
MAX_SECONDS = 10

_VOCODER_CACHE = {}


def _load_cfg() -> dict:
    cfg_path = Path(__file__).resolve().parent.parent / "configs" / "app.yaml"
    if cfg_path.exists():
        with open(cfg_path, "r", encoding="utf-8") as f:
            return yaml.safe_load(f) or {}
    return {}


def load_wav(path: Union[str, Path, Tuple[int, np.ndarray]]) -> torch.Tensor:
    """Load a file (or Gradio audio tuple) as 1D float32 16 kHz mono, at most MAX_SECONDS long."""
    cfg = _load_cfg()
    max_samples = SAMPLE_RATE * int(cfg.get("max_seconds", MAX_SECONDS))
    min_rms_db = float(cfg.get("min_rms_db", -55.0))

    if path is None:
        raise ValueError("No audio provided. Upload or record a clip (up to 10 seconds).")

    if isinstance(path, tuple) and len(path) == 2:
        sr, arr = path
        if arr is None or np.size(arr) == 0:
            raise ValueError("Recorded or uploaded audio is empty.")
        wav = torch.from_numpy(np.asarray(arr, dtype=np.float32))
        if wav.ndim == 2:
            wav = wav.T
        elif wav.ndim == 1:
            wav = wav.unsqueeze(0)
    else:
        file_path = Path(path)
        if not file_path.exists():
            raise ValueError(f"Audio file not found: {file_path}")
        data, sr = sf.read(str(file_path), dtype="float32", always_2d=True)
        wav = torch.from_numpy(data.T.copy())

    if wav.numel() == 0 or not torch.isfinite(wav).all():
        raise ValueError("Audio file is unreadable or contains invalid samples.")

    if wav.abs().max() > 1.5:
        wav = wav / 32768.0

    if wav.ndim > 1 and wav.shape[0] > 1:
        wav = wav.mean(dim=0, keepdim=True)
    elif wav.ndim == 1:
        wav = wav.unsqueeze(0)

    if int(sr) != SAMPLE_RATE:
        wav = torchaudio.functional.resample(wav, orig_freq=int(sr), new_freq=SAMPLE_RATE)

    wav = wav[:, :max_samples].squeeze(0).contiguous()

    rms = torch.sqrt(torch.mean(wav ** 2) + 1e-12)
    rms_db = 20.0 * torch.log10(rms + 1e-12)
    if rms_db < min_rms_db:
        raise ValueError("Audio appears silent. Please speak louder or upload a clearer clip.")

    return wav.to(torch.float32)


def mel(wav: torch.Tensor) -> torch.Tensor:
    """Waveform to log-mel spectrogram (n_mels, frames), using the vocoder's settings."""
    cfg = _load_cfg()
    if wav.ndim == 1:
        wav = wav.unsqueeze(0)

    transform = torchaudio.transforms.MelSpectrogram(
        sample_rate=SAMPLE_RATE,
        n_fft=int(cfg.get("n_fft", 1024)),
        win_length=int(cfg.get("win_length", 1024)),
        hop_length=int(cfg.get("hop_length", 256)),
        n_mels=int(cfg.get("n_mels", 80)),
        f_min=float(cfg.get("f_min", 0.0)),
        f_max=float(cfg.get("f_max", 8000.0)),
        power=1.0,
    ).to(wav.device)

    spec = transform(wav)
    return torch.log(torch.clamp(spec, min=1e-5)).squeeze(0)


def _get_vocoder(device: str = "cpu"):
    cfg = _load_cfg()
    source = cfg.get("vocoder", "speechbrain/tts-hifigan-libritts-16kHz")
    savedir = str(
        Path(__file__).resolve().parent.parent / "pretrained_models" / "hifigan_libritts_16k"
    )
    key = (source, savedir, device)
    if key not in _VOCODER_CACHE:
        from speechbrain.inference.vocoders import HIFIGAN

        _VOCODER_CACHE[key] = HIFIGAN.from_hparams(
            source=source,
            savedir=savedir,
            run_opts={"device": device},
        )
    return _VOCODER_CACHE[key]


def vocode(mel_spec: torch.Tensor, device: str = "cpu") -> np.ndarray:
    """Mel-spectrogram to 16 kHz mono numpy waveform, using the pretrained vocoder."""
    vocoder = _get_vocoder(device=device)
    mel_batch = mel_spec.unsqueeze(0) if mel_spec.ndim == 2 else mel_spec
    with torch.no_grad():
        wav = vocoder.decode_batch(mel_batch.to(device))
    out = wav.squeeze().detach().cpu().numpy().astype(np.float32)
    peak = np.max(np.abs(out)) + 1e-8
    if peak > 1.0:
        out = out / peak
    return out


def mel_to_figure(mel_spec: torch.Tensor, title: str = "Log-Mel Spectrogram"):
    fig, ax = plt.subplots(figsize=(6, 2.6))
    im = ax.imshow(mel_spec.detach().cpu().numpy(), origin="lower", aspect="auto", cmap="magma")
    ax.set_title(title)
    ax.set_xlabel("Frames")
    ax.set_ylabel("Mel Bin")
    fig.colorbar(im, ax=ax, shrink=0.8)
    fig.tight_layout()
    return fig