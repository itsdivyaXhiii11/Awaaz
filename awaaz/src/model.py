# Owner: B
"""Frozen WavLM encoder, four heads and mel decoder.

Interface used by C (`src/infer.py`, `app.py`). Shapes are the agreed contract:

    encode(wav)  -> {"content": LongTensor[T],          # one character per frame (CTC)
                     "speaker": FloatTensor[192],
                     "style":   FloatTensor[64],
                     "room":    FloatTensor[64]}
    decode(codes) -> FloatTensor[80, decoder_frames(T)]  # T = len(codes["content"])

`T = floor((N - 400) / 320) + 1` is WavLM's frame count for N samples at 16 kHz.
`decode` returns a mel with `decoder_frames(T) = ceil(T * 320 / 256)` frames, which
is 1-2 frames shorter than `ceil(N / 256)` from `src.audio.mel()` because WavLM
drops the first 400 samples; training aligns the two. The mel uses the vocoder's
settings (80 mels, hop 256, 16 kHz) so C can pass it straight to `vocode`.

The four heads and the decoder are real modules with random weights. Until
`src/train.py` has run they return dummy values, but the shapes, dtypes and
mel frame count are final, so C can wire and test the app against them.
"""
import math
import os
import warnings

import torch
import torch.nn as nn
import torch.nn.functional as F

from src import audio

# ---------------------------------------------------------------------------
# Contract constants
# ---------------------------------------------------------------------------
ENCODER_HOP = 320  # WavLM's convolutional frontend: 16 kHz -> 50 frames/second
ENCODER_FIELD = 400  # receptive field of that frontend, in samples

# C owns src/audio.py. Until it defines these, fall back to the vocoder's
# settings (speechbrain/tts-hifigan-libritts-16kHz). Once C adds them the
# import below picks them up with no change here.
N_MELS = getattr(audio, "N_MELS", 80)
HOP_LENGTH = getattr(audio, "HOP_LENGTH", 256)
WIN_LENGTH = getattr(audio, "WIN_LENGTH", 1024)
N_FFT = getattr(audio, "N_FFT", WIN_LENGTH)

SPEAKER_DIM = 192
STYLE_DIM = 64
ROOM_DIM = 64
CONTENT_VOCAB = " abcdefghijklmnopqrstuvwxyz'"

# Index 0 is the CTC blank, so characters start at 1.
BLANK = 0
CHAR_TO_ID = {ch: i + 1 for i, ch in enumerate(CONTENT_VOCAB)}
ID_TO_CHAR = {i + 1: ch for i, ch in enumerate(CONTENT_VOCAB)}


def wavlm_frames(n_samples):
    """Number of WavLM frames for `n_samples` of 16 kHz audio."""
    return max(0, (int(n_samples) - ENCODER_FIELD) // ENCODER_HOP + 1)


def mel_frames(n_samples):
    """Number of mel frames `src.audio.mel()` returns for `n_samples` of audio."""
    return math.ceil(n_samples / HOP_LENGTH)


def decoder_frames(n_frames):
    """Number of mel frames `decode` returns for a content code of length `n_frames`."""
    return math.ceil(n_frames * ENCODER_HOP / HOP_LENGTH)


def resample_to_mel_rate(features, frames=None):
    """Resize WavLM-rate features (C, T) to the mel frame rate, (C, frames), by linear
    interpolation along time. `frames` defaults to `decoder_frames(T)`."""
    if features.dim() != 2:
        raise ValueError(f"features must be (C, T), got {tuple(features.shape)}")
    if frames is None:
        frames = decoder_frames(features.shape[-1])
    if frames == features.shape[-1]:
        return features
    out = F.interpolate(
        features.unsqueeze(0), size=frames, mode="linear", align_corners=False
    )
    return out[0]


def text_to_ids(text):
    """Transcript -> LongTensor[L] of character ids.

    Lowercased first. Characters outside the vocabulary (digits, punctuation other
    than the apostrophe) are dropped, runs of whitespace collapse to one space, and
    the CTC blank is never produced.
    """
    kept = "".join(ch for ch in str(text).lower() if ch in CHAR_TO_ID)
    cleaned = " ".join(kept.split())
    return torch.tensor([CHAR_TO_ID[ch] for ch in cleaned], dtype=torch.long)


def ids_to_text(ids):
    """Character ids -> transcript, with blank and unknown ids dropped."""
    return "".join(ID_TO_CHAR.get(int(i), "") for i in ids if int(i) != BLANK)


def greedy_decode(logits, lengths=None):
    """Greedy CTC decode: per frame argmax, collapse repeats, drop blank.

    logits: (T, V) or (B, T, V), unnormalised. lengths: optional (B,) valid frame
    counts. Returns a list of token ids for a single clip, or a list of lists for a
    batch. `ids_to_text` turns the ids into a transcript.
    """
    single = logits.dim() == 2
    if single:
        logits = logits.unsqueeze(0)
    if logits.dim() != 3:
        raise ValueError(f"logits must be (T, V) or (B, T, V), got {tuple(logits.shape)}")
    batch, frames = logits.shape[0], logits.shape[1]
    if lengths is None:
        lengths = [frames] * batch
    best = logits.argmax(dim=-1)

    out = []
    for b in range(batch):
        tokens, prev = [], None
        for idx in best[b, : int(lengths[b])].tolist():
            if idx != prev and idx != BLANK:
                tokens.append(idx)
            prev = idx
        out.append(tokens)
    return out[0] if single else out


def load_config(path=None):
    """Read configs/train.yaml, falling back to the built-in sizes."""
    cfg = {
        "encoder": "microsoft/wavlm-base-plus",
        "freeze_encoder": True,
        "content_vocab": CONTENT_VOCAB,
        "speaker_dim": SPEAKER_DIM,
        "style_dim": STYLE_DIM,
        "room_dim": ROOM_DIM,
        "n_mels": N_MELS,
        "hop_length": HOP_LENGTH,
        "win_length": WIN_LENGTH,
    }
    if path is None:
        here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        path = os.path.join(here, "configs", "train.yaml")
    if os.path.exists(path):
        import yaml

        with open(path) as f:
            cfg.update(yaml.safe_load(f) or {})
    return cfg


class AttentivePool(nn.Module):
    """Collapse (B, T, H) to (B, H) with one learned attention weight per frame."""

    def __init__(self, hidden):
        super().__init__()
        self.score = nn.Linear(hidden, 1)

    def forward(self, hidden):
        w = torch.softmax(self.score(hidden), dim=1)  # B, T, 1
        return (w * hidden).sum(dim=1)  # B, H


class Awaaz(nn.Module):
    """WavLM + four heads + mel decoder."""

    def __init__(self, config=None, encoder=None):
        super().__init__()
        self.cfg = load_config() if config is None else {**load_config(), **config}
        self.n_mels = int(self.cfg["n_mels"])
        self.hop_length = int(self.cfg["hop_length"])
        self.vocab = self.cfg.get("content_vocab") or CONTENT_VOCAB

        self.encoder = encoder if encoder is not None else self._build_encoder()
        hidden = self._hidden_size()

        # Content: one character per frame (CTC).
        self.content_head = nn.Linear(hidden, len(self.vocab) + 1)
        # Speaker, style, room: one vector each.
        self.speaker_head = nn.Sequential(AttentivePool(hidden), nn.Linear(hidden, SPEAKER_DIM))
        self.style_head = nn.Sequential(AttentivePool(hidden), nn.Linear(hidden, STYLE_DIM))
        self.room_head = nn.Sequential(AttentivePool(hidden), nn.Linear(hidden, ROOM_DIM))

        # Mel decoder: the content code carries timing, the other three are
        # broadcast across frames.
        emb = 64
        self.content_emb = nn.Embedding(len(self.vocab) + 1, emb)
        self.cond = nn.Linear(SPEAKER_DIM + STYLE_DIM + ROOM_DIM, emb)
        self.decoder = nn.Sequential(
            nn.Conv1d(2 * emb, 256, kernel_size=5, padding=2),
            nn.GELU(),
            nn.Conv1d(256, 256, kernel_size=5, padding=2),
            nn.GELU(),
            nn.Conv1d(256, self.n_mels, kernel_size=1),
        )

    def _build_encoder(self):
        from transformers import WavLMModel

        encoder = WavLMModel.from_pretrained(self.cfg["encoder"])
        encoder.eval()
        if self.cfg.get("freeze_encoder", True):
            encoder.requires_grad_(False)
        return encoder

    def _hidden_size(self):
        return int(getattr(self.encoder.config, "hidden_size", 768))

    def train(self, mode=True):
        """Keep the frozen encoder in eval mode: dropout must not touch its features."""
        super().train(mode)
        self.encoder.eval()
        return self

    # -- interface ---------------------------------------------------------
    def encode(self, wav, return_logits=False):
        """Waveform (N,) or (1, N) at 16 kHz -> dict of four codes."""
        hidden = self._hidden(wav)  # 1, T, H
        logits = self.content_head(hidden)[0]  # T, V
        codes = {
            "content": logits.argmax(dim=-1),  # T
            "speaker": self.speaker_head(hidden)[0],  # 192
            "style": self.style_head(hidden)[0],  # 64
            "room": self.room_head(hidden)[0],  # 64
        }
        if return_logits:
            codes["content_logits"] = logits
        return codes

    def decode(self, codes):
        """Dict of four codes -> mel-spectrogram (n_mels, mel_frames)."""
        content = codes["content"].long().flatten().unsqueeze(0)  # 1, T
        if content.shape[1] == 0:
            raise ValueError("content code is empty")

        cond = torch.cat(
            [
                codes["speaker"].flatten(),
                codes["style"].flatten(),
                codes["room"].flatten(),
            ]
        ).unsqueeze(0)  # 1, 320

        x = self.content_emb(content)  # 1, T, emb
        c = self.cond(cond).unsqueeze(1).expand(-1, x.shape[1], -1)  # 1, T, emb
        x = torch.cat([x, c], dim=-1).transpose(1, 2)  # 1, 2*emb, T

        mel = self.decoder(x)[0]  # n_mels, T
        return resample_to_mel_rate(mel)

    # -- internals ---------------------------------------------------------
    def _hidden(self, wav):
        x = self._prepare(wav)  # 1, N
        out = self.encoder(x, output_hidden_states=False)
        return out.last_hidden_state  # 1, T, H

    @staticmethod
    def _prepare(wav):
        x = torch.as_tensor(wav, dtype=torch.float32)
        if x.dim() == 2 and x.shape[0] == 1:
            x = x[0]
        elif x.dim() == 2:
            x = x.mean(dim=0)  # downmix anything unexpected to mono
        if x.dim() != 1:
            raise ValueError(f"wav must be (N,) or (1, N), got {tuple(x.shape)}")
        if x.numel() < ENCODER_FIELD:
            raise ValueError(f"wav too short: {x.numel()} samples, need at least {ENCODER_FIELD}")
        x = x - x.mean()
        std = x.std()
        if std > 0:
            x = x / std
        return x.unsqueeze(0)


FACTORS = ("content", "speaker", "style", "room")


def swap_codes(codes_a, codes_b, factor):
    """Copy `codes_a` with one factor replaced by the value from `codes_b`.

    factor: "speaker" | "style" | "room" | "content". Extra keys such as
    "content_logits" are dropped, so the result is a clean four-code dict ready
    for `decode`. Neither input dict is modified.
    """
    if factor not in FACTORS:
        raise ValueError(f"factor must be one of {FACTORS}, got {factor!r}")
    if factor not in codes_b:
        raise KeyError(f"codes_b has no {factor!r} code")
    out = {key: codes_a[key] for key in FACTORS if key in codes_a}
    if factor not in out:
        raise KeyError(f"codes_a has no {factor!r} code")
    out[factor] = codes_b[factor]
    return out


_default_model = None
_default_checkpoint = None


def trainable_state(module):
    """State dict of the trained heads and decoder, without the frozen encoder.

    Checkpoints use this so they stay a few MB instead of carrying a copy of WavLM.
    """
    return {
        key: value
        for key, value in module.state_dict().items()
        if not key.startswith("encoder.")
    }


def load_weights(path, module=None):
    """Load trained heads and decoder from a `src.train` checkpoint.

    Accepts a checkpoint dict with a "model" entry (as written by train.py, e.g.
    ckpt/<run>/best.pt) or a raw state dict. The encoder is left as built. Returns
    the module (a fresh Awaaz when `module` is None).
    """
    state = torch.load(path, map_location="cpu", weights_only=False)
    if isinstance(state, dict) and isinstance(state.get("model"), dict):
        state = state["model"]
    module = Awaaz() if module is None else module
    module.load_state_dict(state, strict=False)
    return module


def _resolve_checkpoint():
    """Checkpoint path from AWAZ_CHECKPOINT, else configs/app.yaml `checkpoint`."""
    env = os.environ.get("AWAZ_CHECKPOINT")
    if env:
        return env
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    cfg_path = os.path.join(root, "configs", "app.yaml")
    if os.path.exists(cfg_path):
        import yaml

        with open(cfg_path) as f:
            ckpt = (yaml.safe_load(f) or {}).get("checkpoint")
        if ckpt:
            return ckpt if os.path.isabs(ckpt) else os.path.join(root, ckpt)
    return None


def get_model(checkpoint=None):
    """Build the model once and reuse it, loading trained heads when available.

    The checkpoint comes from `checkpoint`, else the AWAZ_CHECKPOINT environment
    variable, else `checkpoint` in configs/app.yaml (ckpt/latest.pt). A missing
    file leaves the heads untrained (random) so tests and the UI still run.
    """
    global _default_model, _default_checkpoint
    path = checkpoint if checkpoint is not None else _resolve_checkpoint()
    if _default_model is None or path != _default_checkpoint:
        m = Awaaz()
        if path and os.path.exists(path):
            load_weights(path, m)
        elif path:
            warnings.warn(
                f"checkpoint {path} not found; using untrained heads", stacklevel=2
            )
        _default_model, _default_checkpoint = m.eval(), path
    return _default_model


def encode(wav, return_logits=False):
    """Waveform -> {"content": (T,), "speaker": (192,), "style": (64,), "room": (64,)}."""
    with torch.no_grad():
        return get_model().encode(wav, return_logits=return_logits)


def decode(codes):
    """{"content", "speaker", "style", "room"} -> mel (n_mels, ceil(N / 256))."""
    with torch.no_grad():
        return get_model().decode(codes)
