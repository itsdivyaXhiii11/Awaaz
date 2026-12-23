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


def pair_consistency_loss(codes_a, codes_b, same_factors, content_key="content_logits"):
    """L1 between the codes of a pair that must agree because they share that factor.

    codes_a, codes_b: dicts from `encode(..., return_logits=True)`, on one device.
    same_factors: factors held equal in both clips, e.g. A's `labels["same"]`.
    Content is compared on `content_logits` when present (same sentence, so the frame
    sequences match after trimming to the shorter one), otherwise on the ids. The
    speaker, style and room vectors are compared directly. Returns a scalar mean over
    the shared factors; raises ValueError when there is no shared factor.
    """
    same = [f for f in same_factors if f in ("content", "speaker", "style", "room")]
    if not same:
        raise ValueError(f"no shared factor to compare: {same_factors!r}")

    total = None
    for factor in same:
        if factor == "content" and content_key in codes_a and content_key in codes_b:
            a, b = codes_a[content_key], codes_b[content_key]
            frames = min(a.shape[0], b.shape[0])
            term = F.l1_loss(a[:frames], b[:frames])
        elif factor == "content":
            a, b = codes_a["content"].float(), codes_b["content"].float()
            frames = min(a.shape[0], b.shape[0])
            term = F.l1_loss(a[:frames], b[:frames])
        else:
            term = F.l1_loss(codes_a[factor].float(), codes_b[factor].float())
        total = term if total is None else total + term
    return total / len(same)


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
