# Owner: B
"""CTC, pair consistency, gradient reversal and cross-covariance losses."""
import torch
import torch.nn.functional as F

FACTORS = ("content", "speaker", "style", "room")


class _GradientReversal(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, coeff):
        ctx.coeff = float(coeff)
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad):
        return -ctx.coeff * grad, None


def gradient_reverse(x, coeff=1.0):
    """Identity in the forward pass; multiplies the gradient by `-coeff` in backward."""
    return _GradientReversal.apply(x, coeff)


def ramp_weight(step, target, ramp_steps):
    """Linear ramp from 0 to `target` over `ramp_steps` optimizer steps, then constant."""
    if not target:
        return 0.0
    if ramp_steps <= 0:
        return float(target)
    return float(target) * min(1.0, (step + 1) / float(ramp_steps))


class CodeProbe(torch.nn.Module):
    """Small classifier that reads one code through a gradient reversal layer.

    The probe learns normally; the code it reads receives the negated gradient.
    """

    def __init__(self, dim, n_classes, hidden=128):
        super().__init__()
        self.net = torch.nn.Sequential(
            torch.nn.Linear(dim, hidden),
            torch.nn.GELU(),
            torch.nn.Linear(hidden, n_classes),
        )

    def forward(self, code, coeff=1.0):
        return self.net(gradient_reverse(code, coeff))


class AdversarialProbes(torch.nn.Module):
    """One probe per (code, factor) pair where the factor is not the code itself.

    Inputs are a batch of code summaries {factor: (B, D)} and class targets
    {factor: LongTensor[B]}. The forward pass returns the mean cross-entropy over
    all probes as a scalar, with gradients reversed into the codes.
    """

    def __init__(self, code_dims, factor_classes, hidden=128):
        super().__init__()
        self.probes = torch.nn.ModuleDict()
        for code in FACTORS:
            for target in FACTORS:
                if code == target:
                    continue
                if code not in code_dims or target not in factor_classes:
                    continue
                self.probes[f"{code}__{target}"] = CodeProbe(
                    int(code_dims[code]), int(factor_classes[target]), hidden
                )

    def forward(self, code_batch, targets, coeff=1.0):
        terms = []
        for name, probe in self.probes.items():
            code, target = name.split("__")
            if code in code_batch and target in targets:
                terms.append(F.cross_entropy(probe(code_batch[code], coeff), targets[target]))
        if not terms:
            return next(iter(code_batch.values())).new_zeros(())
        return torch.stack(terms).mean()


def cross_covariance_loss(codes):
    """Penalise linear correlation between every pair of codes in a batch.

    codes: {factor: FloatTensor[B, D]} (content summarised to a vector per clip).
    Each code is standardised across the batch, then the mean squared entry of the
    cross-covariance `a^T b / (B - 1)` is averaged over all pairs of codes. Zero when
    the codes are uncorrelated across the batch.
    """
    names = list(codes)
    if len(names) < 2:
        return next(iter(codes.values())).float().new_zeros(())
    std = {}
    for name in names:
        x = codes[name].float()
        x = x - x.mean(dim=0, keepdim=True)
        x = x / (x.std(dim=0, keepdim=True) + 1e-6)
        std[name] = x
    total, pairs = None, 0
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            a, b = std[names[i]], std[names[j]]
            cov = a.T @ b / max(a.shape[0] - 1, 1)
            term = (cov**2).mean()
            total = term if total is None else total + term
            pairs += 1
    return total / pairs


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
