# Owner: B
"""CTC, pair consistency, gradient reversal and cross-covariance losses."""
import torch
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


def ctc_loss(logits, targets, input_lengths, target_lengths, blank=0):
    """CTC loss on unnormalised content logits.

    logits: (T, V) for one clip or (B, T, V) for a batch. targets: 1-D LongTensor of
    character ids for one clip, or (B, L) padded for a batch. targets must not contain
    `blank`, and each target length must be at most its input length. Returns a scalar.
    """
    log_probs = logits.log_softmax(dim=-1)
    if log_probs.dim() == 2:
        lengths, target_lengths = (int(input_lengths),), (int(target_lengths),)
        if targets.dim() == 2:
            targets = targets[0]
    else:
        device = log_probs.device
        lengths = torch.as_tensor(input_lengths, dtype=torch.long, device=device).flatten()
        target_lengths = torch.as_tensor(
            target_lengths, dtype=torch.long, device=device
        ).flatten()
    return F.ctc_loss(
        log_probs,
        targets,
        lengths,
        target_lengths,
        blank=blank,
        zero_infinity=True,
    )
