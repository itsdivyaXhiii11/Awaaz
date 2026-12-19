# Owner: A
"""Metrics, swap tests and baseline comparisons. Writes tables and figures to results/."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    roc_curve,
)

from src import probes
from src.audio import SAMPLE_RATE, vocode
from src.data import (
    DEFAULT_CONFIG_PATH,
    build_speaker_probe_items,
    get_pairs,
    load_config,
    normalize_text,
)
from src.model import decode, encode


def _levenshtein(seq_a: list[str] | str, seq_b: list[str] | str) -> int:
    n, m = len(seq_a), len(seq_b)
    if n == 0:
        return m
    if m == 0:
        return n
    prev = list(range(m + 1))
    for i in range(1, n + 1):
        curr = [i] + [0] * m
        ai = seq_a[i - 1]
        for j in range(1, m + 1):
            cost = 0 if ai == seq_b[j - 1] else 1
            curr[j] = min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + cost)
        prev = curr
    return prev[m]


def compute_wer_cer(refs: list[str], hyps: list[str]) -> dict[str, float]:
    """Compute Word Error Rate (WER) and Character Error Rate (CER).

    Normalizes both reference and hypothesis strings with ``normalize_text``.
    Uses ``jiwer`` when installed, falling back to exact Levenshtein distance.

    Args:
        refs: List of reference transcripts.
        hyps: List of hypothesis transcripts (same length as ``refs``).

    Returns:
        Dict with ``wer``, ``cer`` and ``n_utterances``.
    """
    if len(refs) != len(hyps):
        raise ValueError(f"Length mismatch: len(refs)={len(refs)} != len(hyps)={len(hyps)}")
    if not refs:
        return {"wer": float("nan"), "cer": float("nan"), "n_utterances": 0}

    norm_refs = [normalize_text(r) for r in refs]
    norm_hyps = [normalize_text(h) for h in hyps]

    try:
        import jiwer  # type: ignore

        wer_val = float(jiwer.wer(norm_refs, norm_hyps))
        cer_val = float(jiwer.cer(norm_refs, norm_hyps))
    except ImportError:
        word_edits = sum(_levenshtein(r.split(), h.split()) for r, h in zip(norm_refs, norm_hyps))
        word_total = sum(max(len(r.split()), 0) for r in norm_refs)
        char_edits = sum(_levenshtein(r, h) for r, h in zip(norm_refs, norm_hyps))
        char_total = sum(len(r) for r in norm_refs)
        wer_val = float(word_edits / max(word_total, 1))
        cer_val = float(char_edits / max(char_total, 1))

    return {"wer": wer_val, "cer": cer_val, "n_utterances": len(refs)}


def compute_eer(
    scores: np.ndarray | list[float],
    labels: np.ndarray | list[int],
) -> dict[str, float]:
    """Compute Equal Error Rate (EER) and threshold from verification scores.

    Args:
        scores: Similarity scores, shape ``(N,)`` (higher = same speaker).
        labels: Binary ground truth labels, shape ``(N,)`` (1 = same, 0 = different).

    Returns:
        Dict with ``eer`` in ``[0, 1]``, ``threshold``, and ``n_trials``.
    """
    s = np.asarray(scores, dtype=np.float64).reshape(-1)
    y = np.asarray(labels, dtype=np.int32).reshape(-1)
    if s.size == 0 or len(np.unique(y)) < 2:
        return {"eer": float("nan"), "threshold": float("nan"), "n_trials": int(s.size)}

    fpr, tpr, thresholds = roc_curve(y, s, pos_label=1)
    fnr = 1.0 - tpr
    idx = int(np.nanargmin(np.abs(fnr - fpr)))
    eer = float(0.5 * (fpr[idx] + fnr[idx]))
    thresh = float(thresholds[idx]) if idx < len(thresholds) else float("nan")
    return {"eer": eer, "threshold": thresh, "n_trials": int(s.size)}


def speaker_verification_eer(
    embeddings: np.ndarray,
    speaker_ids: list[str] | np.ndarray,
) -> dict[str, float]:
    """Compute cosine-similarity EER across all unique utterance pairs.

    Args:
        embeddings: Speaker embeddings array, shape ``(N, D)``.
        speaker_ids: Speaker ID per utterance, length ``N``.

    Returns:
        Dict from ``compute_eer`` plus ``n_speakers`` and ``n_utterances``.
    """
    emb = np.asarray(embeddings, dtype=np.float64)
    spk = np.asarray([str(x) for x in speaker_ids])
    n = len(spk)
    if n < 2:
        return {
            "eer": float("nan"),
            "threshold": float("nan"),
            "n_trials": 0,
            "n_speakers": int(len(np.unique(spk))),
            "n_utterances": n,
        }

    norms = np.linalg.norm(emb, axis=1, keepdims=True)
    emb_norm = emb / np.maximum(norms, 1e-12)
    sim = emb_norm @ emb_norm.T

    tri_i, tri_j = np.triu_indices(n, k=1)
    scores = sim[tri_i, tri_j]
    labels = (spk[tri_i] == spk[tri_j]).astype(np.int32)
    res = compute_eer(scores, labels)
    res["n_speakers"] = int(len(np.unique(spk)))
    res["n_utterances"] = n
    return res


def compute_classification_metrics(
    y_true: list[Any] | np.ndarray,
    y_pred: list[Any] | np.ndarray,
) -> dict[str, float]:
    """Compute accuracy, Macro-F1 and uniform chance level for style/gender.

    Args:
        y_true: Ground-truth labels, length ``N``.
        y_pred: Predicted labels, length ``N``.

    Returns:
        Dict with ``accuracy``, ``macro_f1``, ``chance``, ``n_classes``, ``n_samples``.
    """
    yt = [str(x) for x in y_true]
    yp = [str(x) for x in y_pred]
    if not yt or len(yt) != len(yp):
        raise ValueError("y_true and y_pred must be non-empty and have equal length.")
    classes = sorted(set(yt))
    n_classes = len(classes)
    return {
        "accuracy": float(accuracy_score(yt, yp)),
        "macro_f1": float(f1_score(yt, yp, average="macro", zero_division=0)),
        "chance": float(1.0 / max(n_classes, 1)),
        "n_classes": n_classes,
        "n_samples": len(yt),
    }


def compute_rt60_error(
    true_rt60: np.ndarray | list[float],
    pred_rt60: np.ndarray | list[float],
) -> dict[str, float]:
    """Compute RT60 regression errors (MAE, RMSE, max abs error, Pearson r).

    Args:
        true_rt60: Reference RT60 values in seconds, shape ``(N,)``.
        pred_rt60: Estimated RT60 values in seconds, shape ``(N,)``.

    Returns:
        Dict with ``mae``, ``rmse``, ``max_error``, ``pearson_r``, ``n_samples``.
    """
    yt = np.asarray(true_rt60, dtype=np.float64).reshape(-1)
    yp = np.asarray(pred_rt60, dtype=np.float64).reshape(-1)
    valid = np.isfinite(yt) & np.isfinite(yp)
    yt = yt[valid]
    yp = yp[valid]
    if yt.size == 0:
        return {
            "mae": float("nan"),
            "rmse": float("nan"),
            "max_error": float("nan"),
            "pearson_r": float("nan"),
            "n_samples": 0,
        }

    mae = float(mean_absolute_error(yt, yp))
    rmse = float(np.sqrt(mean_squared_error(yt, yp)))
    max_err = float(np.max(np.abs(yt - yp)))
    if yt.size >= 2 and np.std(yt) > 1e-12 and np.std(yp) > 1e-12:
        r = float(np.corrcoef(yt, yp)[0, 1])
    else:
        r = float("nan")
    return {
        "mae": mae,
        "rmse": rmse,
        "max_error": max_err,
        "pearson_r": r,
        "n_samples": int(yt.size),
    }


def compute_audio_quality(
    refs: list[np.ndarray],
    degs: list[np.ndarray],
    sample_rate: int = SAMPLE_RATE,
) -> dict[str, Any]:
    """Compute mean STOI and PESQ between reference and reconstructed waveforms.

    Gracefully returns ``None`` for metrics whose optional package (``pystoi``,
    ``pesq``) is not installed or fails on short clips.

    Args:
        refs: List of reference 1D float32 waveforms.
        degs: List of degraded/reconstructed 1D float32 waveforms.
        sample_rate: Audio sampling rate in Hz (default ``SAMPLE_RATE`` = 16000).

    Returns:
        Dict with ``stoi``, ``pesq``, ``n_samples``, and optional error notes.
    """
    if len(refs) != len(degs):
        raise ValueError("refs and degs must have equal length.")

    result: dict[str, Any] = {
        "stoi": None,
        "pesq": None,
        "n_samples": len(refs),
        "notes": [],
    }
    if not refs:
        return result

    try:
        from pystoi import stoi  # type: ignore

        vals = []
        for r, d in zip(refs, degs):
            n = min(len(r), len(d))
            if n < int(0.3 * sample_rate):
                continue
            vals.append(
                float(stoi(np.asarray(r[:n]), np.asarray(d[:n]), sample_rate, extended=False))
            )
        if vals:
            result["stoi"] = float(np.mean(vals))
    except ImportError:
        result["notes"].append("pystoi not installed")
    except Exception as exc:
        result["notes"].append(f"stoi failed: {exc}")

    try:
        from pesq import pesq  # type: ignore

        mode = "wb" if sample_rate >= 16000 else "nb"
        vals = []
        for r, d in zip(refs, degs):
            n = min(len(r), len(d))
            if n < int(0.3 * sample_rate):
                continue
            vals.append(float(pesq(sample_rate, np.asarray(r[:n]), np.asarray(d[:n]), mode)))
        if vals:
            result["pesq"] = float(np.mean(vals))
    except ImportError:
        result["notes"].append("pesq not installed")
    except Exception as exc:
        result["notes"].append(f"pesq failed: {exc}")

    return result


def evaluate_swap(
    swapped_meta: dict[str, Any],
    source_a_meta: dict[str, Any],
    target_b_meta: dict[str, Any],
    factor: str,
    max_wer_increase: float = 0.05,
) -> dict[str, Any]:
    """Check whether a single-factor swap changed only the requested factor.

    Args:
        swapped_meta: Measured attributes of the swapped output clip.
            Supported keys: ``wer``, ``speaker_sim_to_a``, ``speaker_sim_to_b``,
            ``style``, ``rt60``.
        source_a_meta: Attributes of clip A (content/unswapped anchor).
        target_b_meta: Attributes of donor clip B (source of swapped factor).
        factor: Swapped factor (``speaker | style | room``).
        max_wer_increase: Maximum allowed WER rise over clip A (proposal: 0.05).

    Returns:
        Dict with ``factor``, ``target_moved_to_b``, ``non_target_preserved``,
        ``wer_delta``, ``passed``.
    """
    if factor not in ("speaker", "style", "room"):
        raise ValueError(f"Unsupported swap factor {factor!r}.")

    wer_a = source_a_meta.get("wer")
    wer_s = swapped_meta.get("wer")
    wer_delta = (
        float(wer_s - wer_a)
        if (wer_a is not None and wer_s is not None and np.isfinite(wer_a) and np.isfinite(wer_s))
        else None
    )
    wer_ok = True if wer_delta is None else bool(wer_delta <= max_wer_increase)

    checks: dict[str, bool] = {"content_wer_ok": wer_ok}
    if factor == "speaker":
        target_ok = bool(
            swapped_meta.get("speaker_sim_to_b", -1.0) > swapped_meta.get("speaker_sim_to_a", 1.0)
        )
        if "style" in swapped_meta and "style" in source_a_meta:
            checks["style_preserved"] = swapped_meta["style"] == source_a_meta["style"]
        if "rt60" in swapped_meta and "rt60" in source_a_meta and "rt60" in target_b_meta:
            da = abs(float(swapped_meta["rt60"]) - float(source_a_meta["rt60"]))
            db = abs(float(swapped_meta["rt60"]) - float(target_b_meta["rt60"]))
            checks["room_preserved"] = da <= db
    elif factor == "style":
        target_ok = bool(swapped_meta.get("style") == target_b_meta.get("style"))
        if "speaker_sim_to_a" in swapped_meta and "speaker_sim_to_b" in swapped_meta:
            checks["speaker_preserved"] = (
                swapped_meta["speaker_sim_to_a"] >= swapped_meta["speaker_sim_to_b"]
            )
        if "rt60" in swapped_meta and "rt60" in source_a_meta and "rt60" in target_b_meta:
            da = abs(float(swapped_meta["rt60"]) - float(source_a_meta["rt60"]))
            db = abs(float(swapped_meta["rt60"]) - float(target_b_meta["rt60"]))
            checks["room_preserved"] = da <= db
    else:  # room
        da = abs(float(swapped_meta["rt60"]) - float(source_a_meta["rt60"]))
        db = abs(float(swapped_meta["rt60"]) - float(target_b_meta["rt60"]))
        target_ok = bool(db < da)
        if "speaker_sim_to_a" in swapped_meta and "speaker_sim_to_b" in swapped_meta:
            checks["speaker_preserved"] = (
                swapped_meta["speaker_sim_to_a"] >= swapped_meta["speaker_sim_to_b"]
            )
        if "style" in swapped_meta and "style" in source_a_meta:
            checks["style_preserved"] = swapped_meta["style"] == source_a_meta["style"]

    non_target_ok = all(checks.values())
    return {
        "factor": factor,
        "target_moved_to_b": target_ok,
        "non_target_preserved": non_target_ok,
        "wer_delta": wer_delta,
        "checks": checks,
        "passed": bool(target_ok and non_target_ok),
    }


def write_listening_test_template(out_path: str | Path, n_clips: int = 20) -> str:
    """Create a blind listening test CSV template for human ratings.

    Args:
        out_path: Destination CSV path.
        n_clips: Number of blank rows to pre-populate.

    Returns:
        String path to the written CSV file.
    """
    path = Path(out_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "clip_id",
        "condition",
        "audio_file",
        "naturalness_mos_1_5",
        "speaker_match_1_5",
        "style_match_1_5",
        "room_match_1_5",
        "notes",
    ]
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for i in range(1, n_clips + 1):
            writer.writerow({"clip_id": f"clip_{i:02d}", "condition": "", "audio_file": ""})
    return str(path)


def compare_runs(
    baseline_json: str | Path,
    candidate_json: str | Path,
    out_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Compare a candidate evaluation JSON against a baseline evaluation JSON.

    Args:
        baseline_json: Path to baseline probe/eval JSON produced by ``run_probes`` or ``eval.py``.
        candidate_json: Path to candidate checkpoint JSON.
        out_dir: Optional directory to write comparison markdown/CSV/JSON.

    Returns:
        Comparison summary dictionary.
    """
    with open(baseline_json, encoding="utf-8") as f:
        base = json.load(f)
    with open(candidate_json, encoding="utf-8") as f:
        cand = json.load(f)

    b_probe = base.get("probes", base)
    c_probe = cand.get("probes", cand)
    cmp_res = probes.compare_probe_matrices(b_probe, c_probe)
    delta_df: pd.DataFrame = cmp_res["delta_matrix"]

    summary = {
        "baseline": str(baseline_json),
        "candidate": str(candidate_json),
        "diagonal_gain_mean": cmp_res["diagonal_gain_mean"],
        "off_diagonal_leakage_delta_mean": cmp_res["off_diagonal_leakage_delta_mean"],
        "leaks_less_than_baseline": cmp_res["leaks_less_than_baseline"],
        "delta_matrix": delta_df.to_dict(orient="index"),
    }

    if out_dir is not None:
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        delta_df.to_csv(out / "comparison_delta_matrix.csv")
        with open(out / "comparison_summary.json", "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)
        lines = [
            "# Baseline vs Candidate Leakage Comparison",
            "",
            f"- Baseline: `{baseline_json}`",
            f"- Candidate: `{candidate_json}`",
            f"- Mean diagonal gain: `{summary['diagonal_gain_mean']:.4f}`",
            (
                "- Mean off-diagonal leakage delta: "
                f"`{summary['off_diagonal_leakage_delta_mean']:.4f}`"
            ),
            f"- Leaks less than baseline: `{summary['leaks_less_than_baseline']}`",
            "",
            "## Delta matrix (candidate - baseline)",
            "",
            (
                delta_df.round(4).to_markdown()
                if hasattr(delta_df, "to_markdown")
                else delta_df.to_string()
            ),
            "",
        ]
        (out / "comparison_summary.md").write_text("\n".join(lines), encoding="utf-8")
    return summary


def run_evaluation(
    config_path: str | Path | None = None,
    prefix: str = "eval",
    split: str = "test",
    max_pairs: int | None = None,
) -> dict[str, Any]:
    """Run full probes, reconstruction audio quality and speaker EER using B/C interfaces.

    Calls:
    - ``src.data.get_pairs(split, kind)`` (A)
    - ``src.model.encode(wav)`` / ``src.model.decode(codes)`` (B)
    - ``src.audio.vocode(mel)`` (C)
    """
    base_dir = Path(__file__).resolve().parent.parent
    cfg = load_config(config_path)
    results_dir = base_dir / cfg.get("results_dir", "results")
    results_dir.mkdir(parents=True, exist_ok=True)

    pair_limit = max_pairs or cfg.get("pairs", {}).get("max_pairs_per_kind", {}).get(split, 200)
    pairs = get_pairs(split, "room", config_path=config_path, max_pairs=pair_limit)
    if not pairs:
        raise RuntimeError(f"No {split} pairs available. Run data preparation first.")

    codes_list: list[dict[str, Any]] = []
    labels_list: list[dict[str, Any]] = []
    refs: list[np.ndarray] = []
    recons: list[np.ndarray] = []

    for wav_a, _, meta in pairs:
        codes_a = encode(wav_a)
        codes_list.append(codes_a)
        labels_list.append(meta["a"])
        mel_hat = decode(codes_a)
        wav_hat = vocode(mel_hat)
        wav_hat_np = (
            wav_hat.detach().cpu().numpy() if hasattr(wav_hat, "detach") else np.asarray(wav_hat)
        )
        refs.append(np.asarray(wav_a, dtype=np.float32))
        recons.append(np.asarray(wav_hat_np, dtype=np.float32).reshape(-1))

    probe_cfg = cfg.get("probes", {})
    probe_res = probes.run_probes(
        codes_list,
        labels_list,
        cv_folds=int(probe_cfg.get("cv_folds", 3)),
        test_size=float(probe_cfg.get("test_size", 0.25)),
        max_iter=int(probe_cfg.get("max_iter", 1000)),
        ridge_alpha=float(probe_cfg.get("ridge_alpha", 1.0)),
        stretch_margin=float(probe_cfg.get("stretch_margin", 0.10)),
        seed=int(cfg.get("seed", 0)),
    )
    artifacts = probes.save_probe_artifacts(
        probe_res, results_dir, prefix=f"{prefix}_probe", title=f"Probe Matrix ({prefix})"
    )

    spk_codes = probes.normalize_codes(codes_list).get("speaker")
    eer_res = (
        speaker_verification_eer(spk_codes, [lbl["speaker"] for lbl in labels_list])
        if spk_codes is not None
        else {"eer": float("nan")}
    )
    audio_q = compute_audio_quality(refs, recons, sample_rate=SAMPLE_RATE)

    # Known-speaker on held-out sentences probe (if metadata available).
    spk_probe_report: dict[str, Any] | None = None
    proc_dir = base_dir / cfg.get("processed_dir", "data/processed")
    if (proc_dir / "metadata.csv").exists() and (proc_dir / "rirs.csv").exists():
        meta_df = pd.read_csv(proc_dir / "metadata.csv")
        rir_df = pd.read_csv(proc_dir / "rirs.csv")
        items = build_speaker_probe_items(meta_df, rir_df, seed=int(cfg.get("seed", 0)))
        if items:
            sp_codes = [encode(w) for w, _ in items]
            sp_labels = [lbl for _, lbl in items]
            sp_res = probes.run_probes(
                sp_codes,
                sp_labels,
                factors=["speaker"],
                cv_folds=int(probe_cfg.get("cv_folds", 3)),
                seed=int(cfg.get("seed", 0)),
            )
            spk_probe_report = sp_res["details"].get("speaker")

    report = {
        "prefix": prefix,
        "split": split,
        "n_clips": len(pairs),
        "speaker_eer": eer_res,
        "audio_quality": audio_q,
        "speaker_leakage_known_spk_heldout_sent": spk_probe_report,
        "probe_artifacts": artifacts,
        "probes": {
            "matrix": probe_res["matrix"].to_dict(orient="index"),
            "margin_matrix": probe_res["margin_matrix"].to_dict(orient="index"),
            "chance": probe_res["chance"],
            "checks": probe_res["checks"],
        },
    }
    report_path = results_dir / f"{prefix}_report.json"
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Awaaz Member A evaluation CLI")
    parser.add_argument("--config", default=str(DEFAULT_CONFIG_PATH), help="Path to data.yaml")
    parser.add_argument(
        "--mode",
        choices=("eval", "compare", "listening-template"),
        default="eval",
        help="Evaluation mode.",
    )
    parser.add_argument("--prefix", default="eval", help="Output filename prefix in results/.")
    parser.add_argument("--split", default="test", choices=("train", "val", "test"))
    parser.add_argument("--max-pairs", type=int, default=None)
    parser.add_argument("--baseline", default=None, help="Baseline JSON path for --mode compare.")
    parser.add_argument("--candidate", default=None, help="Candidate JSON path for --mode compare.")
    args = parser.parse_args()

    base_dir = Path(__file__).resolve().parent.parent
    cfg = load_config(args.config)
    results_dir = base_dir / cfg.get("results_dir", "results")

    if args.mode == "listening-template":
        n_clips = int(cfg.get("eval", {}).get("listening_test_clips", 20))
        out = write_listening_test_template(results_dir / "listening_test_template.csv", n_clips)
        print(f"Wrote listening test template to {out}")
    elif args.mode == "compare":
        if not args.baseline or not args.candidate:
            parser.error("--mode compare requires both --baseline and --candidate JSON paths.")
        summary = compare_runs(args.baseline, args.candidate, out_dir=results_dir)
        print(json.dumps(summary, indent=2))
    else:
        report = run_evaluation(
            config_path=args.config,
            prefix=args.prefix,
            split=args.split,
            max_pairs=args.max_pairs,
        )
        print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
