"""Interface and unit tests for Member A modules (data, probes, eval). Owner: A."""
from __future__ import annotations

import wave
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src import data, probes
from src import eval as eval_mod
from src.audio import SAMPLE_RATE


def _write_wav(path: Path, wav: np.ndarray, sr: int = SAMPLE_RATE) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pcm = np.clip(wav, -1.0, 1.0)
    pcm16 = (pcm * 32767.0).astype(np.int16)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm16.tobytes())


def _make_synthetic_dataset(tmp_path: Path):
    """Build a small synthetic SynSpeech + RIR-Mega dataset on disk."""
    rng = np.random.default_rng(42)
    styles = ["default", "friendly", "sad", "whispering"]
    speakers = [(f"spk_{i:02d}", "f" if i % 2 == 0 else "m") for i in range(10)]
    sentences = [f"the quick brown fox number {i} jumps" for i in range(12)]

    speech_rows = []
    for spk_id, gender in speakers:
        for s_idx, text in enumerate(sentences):
            for style in styles:
                wav_path = tmp_path / "speech" / spk_id / f"s{s_idx}_{style}.wav"
                t = np.linspace(0, 0.5, int(0.5 * SAMPLE_RATE), endpoint=False)
                tone = 0.3 * np.sin(2 * np.pi * (220 + s_idx * 15) * t).astype(np.float32)
                tone += 0.01 * rng.standard_normal(t.shape).astype(np.float32)
                _write_wav(wav_path, tone)
                speech_rows.append(
                    {
                        "path": str(wav_path),
                        "text": text,
                        "sentence_id": data.make_sentence_id(text),
                        "speaker": spk_id,
                        "gender": gender,
                        "style": style,
                    }
                )

    rir_specs = [
        ("rir_0", "office_small", 0.22),
        ("rir_1", "living_room", 0.30),
        ("rir_2", "classroom", 0.52),
        ("rir_3", "classroom", 0.60),
        ("rir_4", "hall", 1.15),
        ("rir_5", "auditorium", 1.45),
        ("rir_6", "office_small", 0.28),
        ("rir_7", "classroom", 0.48),
        ("rir_8", "hall", 0.95),
        ("rir_9", "corridor", 0.80),
    ]
    rir_rows = []
    for rid, fam, rt60 in rir_specs:
        rir_path = tmp_path / "rirs" / f"{rid}.wav"
        n = int(min(1.5, max(0.3, rt60)) * SAMPLE_RATE)
        t = np.arange(n, dtype=np.float32) / SAMPLE_RATE
        decay = np.exp(-6.9078 * t / rt60)
        rir = (decay * rng.standard_normal(n)).astype(np.float32)
        rir[0] = 1.0
        _write_wav(rir_path, rir / max(np.max(np.abs(rir)), 1e-6))
        rir_rows.append(
            {
                "room_id": rid,
                "rir_path": str(rir_path),
                "family": fam,
                "rt60": rt60,
                "orig_split": "unspecified",
            }
        )

    return pd.DataFrame(speech_rows), pd.DataFrame(rir_rows)


def test_get_pairs_exists():
    assert callable(data.get_pairs)


def test_shared_sentences_and_disjoint_splits(tmp_path: Path):
    speech_df, rir_df = _make_synthetic_dataset(tmp_path)
    sharing = data.check_shared_sentences(speech_df)
    assert sharing["n_speakers"] == 10
    assert sharing["n_sentences"] == 12
    assert sharing["sentences_shared_by_all_speakers"] == 12
    assert sharing["can_build_speaker_pairs"] is True
    assert sharing["can_build_style_pairs"] is True
    assert sharing["can_build_content_pairs"] is True

    meta_df, rir_split_df, splits = data.make_splits(
        speech_df,
        rir_df,
        held_out_speakers=3,
        val_speakers=2,
        held_out_sentences=3,
        val_sentences=2,
        held_out_rooms_fraction=0.3,
        val_rooms_fraction=0.2,
        seed=0,
    )
    report = data.verify_splits(meta_df, splits)
    assert report["ok"] is True
    assert report["counts"]["train"] > 0
    assert report["counts"]["test"] > 0
    assert report["counts"]["speaker_probe"] > 0

    presets = data.select_room_presets(rir_split_df, splits)
    assert set(presets.keys()) == {"small_room", "classroom", "hall"}
    test_rooms = set(splits["rooms"]["test"])
    for preset in presets.values():
        assert preset["room_id"] in test_rooms


@pytest.mark.parametrize("kind", ["speaker", "style", "room", "content"])
def test_single_factor_pairs(tmp_path: Path, kind: str):
    speech_df, rir_df = _make_synthetic_dataset(tmp_path)
    meta_df, rir_split_df, _ = data.make_splits(
        speech_df,
        rir_df,
        held_out_speakers=3,
        val_speakers=2,
        held_out_sentences=3,
        val_sentences=2,
        held_out_rooms_fraction=0.3,
        val_rooms_fraction=0.2,
        seed=0,
    )
    pairs = data.get_pairs(
        "train",
        kind,
        metadata_df=meta_df,
        rir_df=rir_split_df,
        max_pairs=8,
        seed=0,
    )
    assert len(pairs) > 0
    check = data.verify_pairs(pairs, kind)
    assert check["ok"] is True
    wav_a, wav_b, labels = pairs[0]
    assert wav_a.ndim == 1 and wav_b.ndim == 1
    assert wav_a.dtype == np.float32 and wav_b.dtype == np.float32
    assert labels["kind"] == kind


def test_rt60_estimation_and_convolution():
    rng = np.random.default_rng(7)
    target_rt60 = 0.50
    n = int(1.5 * SAMPLE_RATE)
    t = np.arange(n, dtype=np.float64) / SAMPLE_RATE
    rir = np.exp(-6.9078 * t / target_rt60) * rng.standard_normal(n)
    rir[0] = 1.0

    est = data.estimate_rt60(rir, SAMPLE_RATE)
    assert abs(est - target_rt60) < 0.08

    speech = 0.5 * np.sin(2 * np.pi * 300 * np.arange(8000) / SAMPLE_RATE).astype(np.float32)
    rev = data.convolve_rir(speech, rir, normalize_peak=0.95)
    assert rev.shape == speech.shape
    assert np.isclose(np.max(np.abs(rev)), 0.95, atol=1e-4)


def test_probes_disentangled_vs_entangled(tmp_path: Path):
    rng = np.random.default_rng(123)
    n = 120
    n_spk, n_style, n_sent = 4, 4, 6
    spk = np.repeat(np.arange(n_spk), n // n_spk)
    style = np.tile(np.arange(n_style), n // n_style)
    sent = rng.integers(0, n_sent, size=n)
    rt60 = rng.uniform(0.15, 1.5, size=n)

    def one_hot(idx: np.ndarray, k: int) -> np.ndarray:
        m = np.zeros((len(idx), k), dtype=np.float64)
        m[np.arange(len(idx)), idx] = 3.0
        return m + 0.2 * rng.standard_normal((len(idx), k))

    clean_codes = {
        "content": one_hot(sent, n_sent)[:, None, :].repeat(5, axis=1),  # (N, T, C)
        "speaker": one_hot(spk, n_spk),
        "style": one_hot(style, n_style),
        "room": np.column_stack([rt60, rt60 * 0.5]) + 0.02 * rng.standard_normal((n, 2)),
    }
    labels = {
        "content": [f"sent_{s}" for s in sent],
        "speaker": [f"spk_{s}" for s in spk],
        "style": [f"style_{s}" for s in style],
        "room": rt60,
        "sentence_id": [f"sent_{s}" for s in sent],
    }

    clean_res = probes.run_probes(clean_codes, labels, cv_folds=3, seed=0)
    assert clean_res["matrix"].shape == (4, 4)
    assert clean_res["checks"]["all_diagonal_win"] is True
    assert clean_res["checks"]["stretch_passed"] is True

    # Entangled baseline: copy all features into every code.
    shared = np.hstack([clean_codes["speaker"], clean_codes["style"], clean_codes["room"]])
    entangled_codes = {k: shared + 0.05 * rng.standard_normal(shared.shape) for k in clean_codes}
    base_res = probes.run_probes(entangled_codes, labels, cv_folds=3, seed=0)
    cmp = probes.compare_probe_matrices(base_res, clean_res)
    assert cmp["leaks_less_than_baseline"] is True

    artifacts = probes.save_probe_artifacts(clean_res, tmp_path / "results", prefix="test_clean")
    for p in artifacts.values():
        assert Path(p).exists()


def test_eval_metrics_and_swap():
    wer_res = eval_mod.compute_wer_cer(
        ["hello world", "good morning"], ["hello word", "good morning"]
    )
    assert 0.0 < wer_res["wer"] < 0.5
    assert 0.0 < wer_res["cer"] < 0.5

    # Perfect speaker embeddings => EER == 0.0
    emb = np.array([[1, 0], [0.99, 0.01], [0, 1], [0.01, 0.99]], dtype=np.float64)
    eer_res = eval_mod.speaker_verification_eer(emb, ["a", "a", "b", "b"])
    assert eer_res["eer"] == pytest.approx(0.0, abs=1e-6)

    cls_res = eval_mod.compute_classification_metrics(
        ["sad", "sad", "friendly"], ["sad", "sad", "sad"]
    )
    assert cls_res["accuracy"] == pytest.approx(2.0 / 3.0)
    assert 0.0 < cls_res["macro_f1"] < 1.0

    rt_res = eval_mod.compute_rt60_error([0.2, 0.5, 1.0], [0.25, 0.45, 1.1])
    assert rt_res["mae"] == pytest.approx((0.05 + 0.05 + 0.1) / 3.0, abs=1e-6)
    assert rt_res["pearson_r"] > 0.98

    swap_ok = eval_mod.evaluate_swap(
        swapped_meta={
            "wer": 0.12,
            "speaker_sim_to_a": 0.85,
            "speaker_sim_to_b": 0.2,
            "style": "sad",
            "rt60": 1.1,
        },
        source_a_meta={"wer": 0.10, "style": "sad", "rt60": 0.25},
        target_b_meta={"style": "friendly", "rt60": 1.15},
        factor="room",
        max_wer_increase=0.05,
    )
    assert swap_ok["passed"] is True

    swap_fail_wer = eval_mod.evaluate_swap(
        swapped_meta={
            "wer": 0.25,
            "speaker_sim_to_a": 0.85,
            "speaker_sim_to_b": 0.2,
            "style": "sad",
            "rt60": 1.1,
        },
        source_a_meta={"wer": 0.10, "style": "sad", "rt60": 0.25},
        target_b_meta={"style": "friendly", "rt60": 1.15},
        factor="room",
        max_wer_increase=0.05,
    )
    assert swap_fail_wer["passed"] is False
    assert swap_fail_wer["checks"]["content_wer_ok"] is False
