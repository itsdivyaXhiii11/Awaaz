# Owner: A
"""Leakage probes: train a probe for every factor on every code."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)
from sklearn.model_selection import (
    GroupKFold,
    GroupShuffleSplit,
    KFold,
    StratifiedKFold,
    train_test_split,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, StandardScaler

from src.model import encode  # noqa: F401

DEFAULT_CODES = ("content", "speaker", "style", "room")
DEFAULT_FACTORS = ("content", "speaker", "style", "room")


def _to_numpy(x: Any) -> np.ndarray:
    if hasattr(x, "detach"):
        return x.detach().cpu().numpy()
    return np.asarray(x)


def _pool_sample(sample: Any) -> np.ndarray:
    """Convert a single sample's code (vector or sequence) into a 1D feature vector."""
    arr = _to_numpy(sample).astype(np.float64)
    if arr.ndim == 0:
        return arr.reshape(1)
    if arr.ndim == 1:
        return arr
    # Sequence/frame-level code (T, C) or (..., T, C): flatten leading dims to (T_eff, C)
    if arr.ndim > 2:
        arr = arr.reshape(-1, arr.shape[-1])
    mean = arr.mean(axis=0)
    std = arr.std(axis=0)
    return np.concatenate([mean, std], axis=0)


def normalize_codes(codes: dict[str, Any] | list[dict[str, Any]]) -> dict[str, np.ndarray]:
    """Normalize code inputs into ``{code_name: ndarray(N, D)}``.

    Accepts either:
    - a dict mapping each code name to an array/tensor of shape ``(N, D)`` or ``(N, T, C)``
      (or a list of per-sample arrays/tensors), or
    - a list of per-sample dicts as returned by ``src.model.encode(wav)``.

    Args:
        codes: Dict of code matrices or list of per-sample code dicts.

    Returns:
        Dict mapping code name to float64 2D numpy array of shape ``(N, D)``.
    """
    if isinstance(codes, list):
        if not codes:
            return {}
        code_names = list(codes[0].keys())
        codes_dict: dict[str, Any] = {k: [c[k] for c in codes] for k in code_names}
    else:
        codes_dict = codes

    out: dict[str, np.ndarray] = {}
    for name, val in codes_dict.items():
        if isinstance(val, list):
            pooled = [_pool_sample(item) for item in val]
            max_d = max(p.shape[0] for p in pooled)
            mat = np.zeros((len(pooled), max_d), dtype=np.float64)
            for i, p in enumerate(pooled):
                mat[i, : p.shape[0]] = p
            out[name] = mat
        else:
            arr = _to_numpy(val).astype(np.float64)
            if arr.ndim == 1:
                out[name] = arr.reshape(-1, 1)
            elif arr.ndim == 2:
                out[name] = arr
            elif arr.ndim == 3:
                # (N, T, C) -> mean and std pool over time axis -> (N, 2*C)
                out[name] = np.concatenate([arr.mean(axis=1), arr.std(axis=1)], axis=1)
            else:
                out[name] = arr.reshape(arr.shape[0], -1)
    return out


def normalize_labels(
    labels: dict[str, Any] | list[dict[str, Any]],
) -> tuple[dict[str, np.ndarray], np.ndarray | None]:
    """Normalize label inputs into ``({factor: ndarray(N,)}, sentence_groups)``.

    Accepts either a dict of factor arrays or a list of per-clip metadata dicts
    (mapping ``sentence_id`` -> ``content`` and ``rt60`` -> ``room`` automatically).

    Args:
        labels: Dict of factor arrays or list of per-clip label dicts.

    Returns:
        Tuple of ``(labels_dict, sentence_groups_or_None)``.
    """
    if isinstance(labels, list):
        if not labels:
            return {}, None
        keys = set().union(*[d.keys() for d in labels])
        raw: dict[str, np.ndarray] = {
            k: np.asarray([d.get(k, None) for d in labels], dtype=object) for k in keys
        }
    else:
        raw = {k: _to_numpy(v) for k, v in labels.items()}

    out: dict[str, np.ndarray] = {}
    for k, v in raw.items():
        if k == "sentence_id" and "content" not in raw:
            out["content"] = v
        elif k == "rt60" and "room" not in raw:
            out["room"] = v
        else:
            out[k] = v

    groups = raw.get("sentence_id")
    if groups is None and "content" in out:
        groups = out["content"]
    return out, groups


def _is_regression_factor(factor: str, values: np.ndarray) -> bool:
    if factor in ("room", "rt60"):
        try:
            arr = values.astype(np.float64)
            return bool(np.sum(np.isfinite(arr)) > 0 and len(np.unique(arr[np.isfinite(arr)])) > 2)
        except (TypeError, ValueError):
            return False
    return False


def _fit_classification_probe(
    X: np.ndarray,
    y_raw: np.ndarray,
    groups: np.ndarray | None = None,
    cv_folds: int = 3,
    test_size: float = 0.25,
    max_iter: int = 1000,
    seed: int = 0,
    use_group_split: bool = False,
) -> dict[str, Any]:
    valid = np.asarray([v is not None and str(v) not in ("", "nan", "None") for v in y_raw])
    X = X[valid]
    y_str = np.asarray([str(v) for v in y_raw[valid]])
    grp = np.asarray([str(g) for g in groups[valid]]) if groups is not None else None

    le = LabelEncoder()
    y = le.fit_transform(y_str)
    classes, counts = np.unique(y, return_counts=True)
    n_classes = int(len(classes))
    chance = float(1.0 / max(n_classes, 1))

    if len(y) < 4 or n_classes < 2:
        return {
            "task": "classification",
            "metric": "accuracy",
            "score": float("nan"),
            "accuracy": float("nan"),
            "macro_f1": float("nan"),
            "chance": chance,
            "margin": float("nan"),
            "n_samples": int(len(y)),
            "n_classes": n_classes,
            "protocol": "insufficient_data",
        }

    # Drop classes with < 2 samples if we need stratification, otherwise do plain split.
    pipe = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(max_iter=max_iter, random_state=seed)),
        ]
    )

    y_true_all: list[int] = []
    y_pred_all: list[int] = []
    protocol = "stratified_kfold"

    if use_group_split and grp is not None and len(np.unique(grp)) >= 2:
        n_groups = len(np.unique(grp))
        if n_groups >= max(2, cv_folds):
            splitter = GroupKFold(n_splits=min(cv_folds, n_groups))
            protocol = "group_kfold_heldout_sentences"
            for tr, te in splitter.split(X, y, grp):
                if len(np.unique(y[tr])) < 2:
                    continue
                pipe.fit(X[tr], y[tr])
                y_true_all.extend(y[te].tolist())
                y_pred_all.extend(pipe.predict(X[te]).tolist())
        else:
            gss = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=seed)
            protocol = "group_split_heldout_sentences"
            tr, te = next(gss.split(X, y, grp))
            if len(np.unique(y[tr])) >= 2:
                pipe.fit(X[tr], y[tr])
                y_true_all.extend(y[te].tolist())
                y_pred_all.extend(pipe.predict(X[te]).tolist())
    elif int(np.min(counts)) >= 2:
        n_splits = min(cv_folds, int(np.min(counts)))
        skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
        protocol = f"stratified_{n_splits}fold"
        for tr, te in skf.split(X, y):
            pipe.fit(X[tr], y[tr])
            y_true_all.extend(y[te].tolist())
            y_pred_all.extend(pipe.predict(X[te]).tolist())
    else:
        tr, te = train_test_split(np.arange(len(y)), test_size=test_size, random_state=seed)
        protocol = "random_split"
        if len(np.unique(y[tr])) >= 2:
            pipe.fit(X[tr], y[tr])
            y_true_all.extend(y[te].tolist())
            y_pred_all.extend(pipe.predict(X[te]).tolist())

    if not y_true_all:
        return {
            "task": "classification",
            "metric": "accuracy",
            "score": float("nan"),
            "accuracy": float("nan"),
            "macro_f1": float("nan"),
            "chance": chance,
            "margin": float("nan"),
            "n_samples": int(len(y)),
            "n_classes": n_classes,
            "protocol": "degenerate_split",
        }

    acc = float(accuracy_score(y_true_all, y_pred_all))
    macro_f1 = float(f1_score(y_true_all, y_pred_all, average="macro", zero_division=0))
    return {
        "task": "classification",
        "metric": "accuracy",
        "score": acc,
        "accuracy": acc,
        "macro_f1": macro_f1,
        "chance": chance,
        "margin": float(acc - chance),
        "n_samples": int(len(y)),
        "n_classes": n_classes,
        "protocol": protocol,
    }


def _fit_regression_probe(
    X: np.ndarray,
    y_raw: np.ndarray,
    cv_folds: int = 3,
    ridge_alpha: float = 1.0,
    seed: int = 0,
) -> dict[str, Any]:
    y_arr = np.asarray(y_raw, dtype=np.float64)
    valid = np.isfinite(y_arr)
    X = X[valid]
    y = y_arr[valid]

    if len(y) < 4 or np.std(y) < 1e-12:
        return {
            "task": "regression",
            "metric": "r2_clipped",
            "score": float("nan"),
            "r2": float("nan"),
            "r2_raw": float("nan"),
            "mae": float("nan"),
            "rmse": float("nan"),
            "baseline_mae": float("nan"),
            "chance": 0.0,
            "margin": float("nan"),
            "n_samples": int(len(y)),
            "protocol": "insufficient_data",
        }

    n_splits = min(cv_folds, len(y))
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=seed)
    pipe = Pipeline([("scaler", StandardScaler()), ("reg", Ridge(alpha=ridge_alpha))])

    y_true_all: list[float] = []
    y_pred_all: list[float] = []
    y_base_all: list[float] = []
    for tr, te in kf.split(X):
        pipe.fit(X[tr], y[tr])
        preds = pipe.predict(X[te])
        y_true_all.extend(y[te].tolist())
        y_pred_all.extend(preds.tolist())
        y_base_all.extend([float(np.mean(y[tr]))] * len(te))

    r2_raw = float(r2_score(y_true_all, y_pred_all))
    r2_clipped = float(np.clip(r2_raw, 0.0, 1.0))
    mae = float(mean_absolute_error(y_true_all, y_pred_all))
    rmse = float(np.sqrt(mean_squared_error(y_true_all, y_pred_all)))
    base_mae = float(mean_absolute_error(y_true_all, y_base_all))
    return {
        "task": "regression",
        "metric": "r2_clipped",
        "score": r2_clipped,
        "r2": r2_clipped,
        "r2_raw": r2_raw,
        "mae": mae,
        "rmse": rmse,
        "baseline_mae": base_mae,
        "chance": 0.0,
        "margin": r2_clipped,
        "n_samples": int(len(y)),
        "protocol": f"kfold_{n_splits}",
    }


def run_probes(
    codes: dict[str, Any] | list[dict[str, Any]],
    labels: dict[str, Any] | list[dict[str, Any]],
    factors: list[str] | tuple[str, ...] | None = None,
    code_names: list[str] | tuple[str, ...] | None = None,
    cv_folds: int = 3,
    test_size: float = 0.25,
    max_iter: int = 1000,
    ridge_alpha: float = 1.0,
    stretch_margin: float = 0.10,
    seed: int = 0,
    speaker_group_holdout: bool = True,
) -> dict[str, Any]:
    """Train a linear probe for every factor on every code and return the matrix.

    Follows the build plan:
    - Classification factors (``speaker``, ``style``, ``gender``, ``content``):
      LogisticRegression accuracy, Macro-F1 and chance baseline.
    - For speaker leakage, uses held-out sentence groups when ``speaker_group_holdout=True``
      and sentence IDs are available.
    - Regression factor (``room`` / RT60): Ridge regression R² (clipped to [0, 1]) and MAE.
    - Success check: each code predicts its own factor best.
    - Stretch check: every off-diagonal cell is within ``stretch_margin`` (default 0.10) of chance.

    Args:
        codes: Dict ``{code_name: array(N, D) or (N, T, C)}`` or list of ``encode(wav)`` dicts.
        labels: Dict ``{factor: array(N,)}`` or list of per-clip metadata dicts.
        factors: Factors to probe (defaults to intersection with available labels).
        code_names: Codes to probe (defaults to intersection with available codes).
        cv_folds: Cross-validation fold count.
        test_size: Fallback hold-out fraction.
        max_iter: Max iterations for LogisticRegression.
        ridge_alpha: L2 regularization strength for Ridge regression.
        stretch_margin: Max allowed off-diagonal margin above chance (default 0.10).
        seed: Random seed.
        speaker_group_holdout: Group-split speaker probes by sentence ID when possible.

    Returns:
        Dict with keys ``matrix`` (DataFrame), ``margin_matrix`` (DataFrame),
        ``chance`` (dict), ``details`` (nested dict), ``checks`` (disentanglement checks).
    """
    X_map = normalize_codes(codes)
    y_map, sentence_groups = normalize_labels(labels)

    cols = list(code_names) if code_names is not None else [c for c in DEFAULT_CODES if c in X_map]
    if not cols:
        cols = list(X_map.keys())
    rows = list(factors) if factors is not None else [f for f in DEFAULT_FACTORS if f in y_map]
    if not rows:
        rows = list(y_map.keys())

    # Include gender if present and not explicitly excluded.
    if factors is None and "gender" in y_map and "gender" not in rows:
        rows.append("gender")

    details: dict[str, dict[str, dict[str, Any]]] = {}
    matrix_data: dict[str, dict[str, float]] = {}
    margin_data: dict[str, dict[str, float]] = {}
    chance_map: dict[str, float] = {}

    for factor in rows:
        if factor not in y_map:
            continue
        y_vals = y_map[factor]
        is_reg = _is_regression_factor(factor, y_vals)
        details[factor] = {}
        matrix_data[factor] = {}
        margin_data[factor] = {}

        for code in cols:
            if code not in X_map:
                continue
            X = X_map[code]
            if is_reg:
                res = _fit_regression_probe(
                    X, y_vals, cv_folds=cv_folds, ridge_alpha=ridge_alpha, seed=seed
                )
            else:
                use_grp = (
                    speaker_group_holdout
                    and factor == "speaker"
                    and sentence_groups is not None
                )
                res = _fit_classification_probe(
                    X,
                    y_vals,
                    groups=sentence_groups if use_grp else None,
                    cv_folds=cv_folds,
                    test_size=test_size,
                    max_iter=max_iter,
                    seed=seed,
                    use_group_split=use_grp,
                )
            details[factor][code] = res
            matrix_data[factor][code] = float(res["score"])
            margin_data[factor][code] = float(res["margin"])
            chance_map[factor] = float(res["chance"])

    matrix = pd.DataFrame.from_dict(matrix_data, orient="index", columns=cols)
    margin_matrix = pd.DataFrame.from_dict(margin_data, orient="index", columns=cols)

    # Disentanglement checks.
    diagonal_wins: dict[str, bool] = {}
    off_diag_ok: dict[str, bool] = {}
    for factor in matrix.index:
        if factor not in cols:
            continue
        row = matrix.loc[factor].dropna()
        if factor in row.index and len(row) > 0:
            diag_val = float(row[factor])
            others = row.drop(labels=[factor])
            diagonal_wins[factor] = bool(others.empty or diag_val > float(others.max()))
            for code_name in others.index:
                m = float(margin_matrix.loc[factor, code_name])
                off_diag_ok[f"{factor}<-{code_name}"] = bool(m <= stretch_margin)

    checks = {
        "diagonal_wins": diagonal_wins,
        "all_diagonal_win": bool(diagonal_wins) and all(diagonal_wins.values()),
        "off_diagonal_within_stretch": off_diag_ok,
        "stretch_margin": float(stretch_margin),
        "stretch_passed": bool(off_diag_ok) and all(off_diag_ok.values()),
    }

    return {
        "matrix": matrix,
        "margin_matrix": margin_matrix,
        "chance": chance_map,
        "details": details,
        "checks": checks,
    }


def compare_probe_matrices(
    baseline_result: dict[str, Any],
    candidate_result: dict[str, Any],
) -> dict[str, Any]:
    """Compare a candidate checkpoint's probe matrix against the baseline.

    Reports delta (candidate - baseline) for every cell, plus mean diagonal gain
    and mean off-diagonal leakage drop (negative delta = less leakage).

    Args:
        baseline_result: Output dict from ``run_probes`` (or loaded JSON).
        candidate_result: Output dict from ``run_probes`` (or loaded JSON).

    Returns:
        Summary dictionary with ``delta_matrix`` (DataFrame), ``diagonal_gain_mean``,
        ``off_diagonal_leakage_delta_mean``, and ``leaks_less_than_baseline``.
    """
    b_mat = (
        baseline_result["matrix"]
        if isinstance(baseline_result["matrix"], pd.DataFrame)
        else pd.DataFrame(baseline_result["matrix"])
    )
    c_mat = (
        candidate_result["matrix"]
        if isinstance(candidate_result["matrix"], pd.DataFrame)
        else pd.DataFrame(candidate_result["matrix"])
    )

    common_rows = [r for r in b_mat.index if r in c_mat.index]
    common_cols = [c for c in b_mat.columns if c in c_mat.columns]
    delta = c_mat.loc[common_rows, common_cols] - b_mat.loc[common_rows, common_cols]

    diag_deltas: list[float] = []
    off_deltas: list[float] = []
    for r in common_rows:
        for c in common_cols:
            v = delta.loc[r, c]
            if pd.isna(v):
                continue
            if r == c:
                diag_deltas.append(float(v))
            else:
                off_deltas.append(float(v))

    diag_mean = float(np.mean(diag_deltas)) if diag_deltas else float("nan")
    off_mean = float(np.mean(off_deltas)) if off_deltas else float("nan")
    return {
        "delta_matrix": delta,
        "diagonal_gain_mean": diag_mean,
        "off_diagonal_leakage_delta_mean": off_mean,
        "leaks_less_than_baseline": bool(np.isfinite(off_mean) and off_mean < 0.0),
    }


def save_probe_artifacts(
    result: dict[str, Any],
    out_dir: str | Path,
    prefix: str = "probe",
    title: str | None = None,
) -> dict[str, str]:
    """Write probe matrix CSV, full JSON details, and heatmap PNG to ``out_dir``.

    Args:
        result: Output dictionary from ``run_probes``.
        out_dir: Output directory (typically ``results/``).
        prefix: Filename prefix (e.g. ``baseline_probe``, ``v1_probe``).
        title: Optional plot title.

    Returns:
        Dict of artifact names to saved file paths.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    matrix: pd.DataFrame = result["matrix"]
    margin_matrix: pd.DataFrame = result["margin_matrix"]

    csv_path = out / f"{prefix}_matrix.csv"
    margin_csv_path = out / f"{prefix}_margin_matrix.csv"
    json_path = out / f"{prefix}.json"
    png_path = out / f"{prefix}_heatmap.png"

    matrix.to_csv(csv_path)
    margin_matrix.to_csv(margin_csv_path)

    payload = {
        "matrix": matrix.to_dict(orient="index"),
        "margin_matrix": margin_matrix.to_dict(orient="index"),
        "chance": result["chance"],
        "details": result["details"],
        "checks": result["checks"],
    }
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    fig, ax = plt.subplots(figsize=(6.4, 4.8))
    vals = matrix.to_numpy(dtype=np.float64)
    im = ax.imshow(vals, vmin=0.0, vmax=1.0, cmap="YlGnBu", aspect="auto")
    ax.set_xticks(range(len(matrix.columns)))
    ax.set_xticklabels(list(matrix.columns))
    ax.set_yticks(range(len(matrix.index)))
    ax.set_yticklabels(list(matrix.index))
    ax.set_xlabel("Code")
    ax.set_ylabel("Probed factor")
    ax.set_title(title or f"Probe matrix ({prefix})")

    for i, factor in enumerate(matrix.index):
        chance = result["chance"].get(factor, float("nan"))
        for j, code in enumerate(matrix.columns):
            v = vals[i, j]
            label = "n/a" if np.isnan(v) else f"{v:.2f}\n(ch {chance:.2f})"
            color = "white" if (not np.isnan(v) and v > 0.6) else "black"
            ax.text(j, i, label, ha="center", va="center", color=color, fontsize=8)
            if factor == code:
                rect = plt.Rectangle(
                    (j - 0.5, i - 0.5), 1, 1, fill=False, edgecolor="#d95f02", linewidth=2.2
                )
                ax.add_patch(rect)

    fig.colorbar(im, ax=ax, label="Accuracy (class.) / clipped R² (room)")
    fig.tight_layout()
    fig.savefig(png_path, dpi=150)
    plt.close(fig)

    return {
        "csv": str(csv_path),
        "margin_csv": str(margin_csv_path),
        "json": str(json_path),
        "heatmap": str(png_path),
    }
