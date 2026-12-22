# Owner: B
"""CTC, pair consistency, gradient reversal and cross-covariance losses."""
import torch.nn.functional as F


def mel_l1_loss(pred, target, reduction="mean"):
    """L1 distance between a predicted and a reference mel-spectrogram.

    Both inputs are (n_mels, T). `decode()` emits one or two frames fewer than
    `src.audio.mel()` because WavLM drops the first 400 samples, so both are
    trimmed to the shorter length before the loss.
    """
    if pred.dim() != 2 or target.dim() != 2:
        raise ValueError(
            f"mels must be (n_mels, T), got {tuple(pred.shape)} and {tuple(target.shape)}"
        )
    if pred.shape[0] != target.shape[0]:
        raise ValueError(f"n_mels mismatch: {pred.shape[0]} vs {target.shape[0]}")
    frames = min(pred.shape[-1], target.shape[-1])
    if frames == 0:
        raise ValueError("cannot compare empty mels")
    return F.l1_loss(pred[:, :frames], target[:, :frames], reduction=reduction)
