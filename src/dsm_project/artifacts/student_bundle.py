"""Portable, self-contained serialization for student-authored ML artifacts.

This module saves and loads student-authored estimators from
``src/dsm_project/algorithms/student/`` using pure JSON (``manifest.json``)
and NumPy binary archives (``weights.npz``), avoiding ``pickle``/``joblib``
and keeping zero ``scikit-learn`` imports.
"""

from __future__ import annotations

import json
import platform
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike, NDArray

from dsm_project.algorithms.registry import create_student_algorithm
from dsm_project.data.bibb_modeling import (
    PRE_OUTCOME_FEATURE_COLUMNS,
    assign_grouped_train_test_split,
)

STUDENT_ARTIFACT_SCHEMA_VERSION = 1
DEFAULT_LOCAL_BIBB_PATH = Path("data/local/bibb_dazubi_modeling_table.csv")
DEFAULT_FIXTURE_BIBB_PATH = Path("data/fixtures/bibb_dazubi_sample.csv")
TARGET_COLUMN = "early_termination_rate_lq_pct"


@dataclass(frozen=True)
class StudentArtifactBundle:
    """Loaded student estimator together with its scaler, threshold, and metadata.

    Parameters
    ----------
    estimator
        Reconstructed student estimator instance with fitted ``*_`` attributes.
    manifest
        JSON-serializable metadata dictionary including ``schema_version``,
        ``model_name``, ``feature_names``, ``q75_threshold``,
        ``reference_stats``, ``holdout_metrics``, and ``data_provenance``.
    scaler_mean
        Per-feature training mean vector of shape ``(n_features,)``.
    scaler_scale
        Per-feature training standard deviation vector of shape ``(n_features,)``.
    """

    estimator: Any
    manifest: dict[str, Any]
    scaler_mean: NDArray[np.float64]
    scaler_scale: NDArray[np.float64]


def _serialize_tree_node(node: Any) -> dict[str, Any]:
    """Recursively convert a ``_TreeNode`` into a JSON-serializable dict."""
    return {
        "value": np.asarray(node.value, dtype=float).tolist(),
        "impurity": float(node.impurity),
        "n_samples": int(node.n_samples),
        "feature_index": None
        if node.feature_index is None
        else int(node.feature_index),
        "threshold": None if node.threshold is None else float(node.threshold),
        "left": None if node.left is None else _serialize_tree_node(node.left),
        "right": None if node.right is None else _serialize_tree_node(node.right),
    }


def _deserialize_tree_node(payload: Mapping[str, Any]) -> Any:
    """Reconstruct a ``_TreeNode`` from a serialized dictionary."""
    from dsm_project.algorithms.student.trees import _TreeNode

    left = None if payload["left"] is None else _deserialize_tree_node(payload["left"])
    right = (
        None if payload["right"] is None else _deserialize_tree_node(payload["right"])
    )
    return _TreeNode(
        value=np.asarray(payload["value"], dtype=float),
        impurity=float(payload["impurity"]),
        n_samples=int(payload["n_samples"]),
        feature_index=payload["feature_index"],
        threshold=payload["threshold"],
        left=left,
        right=right,
    )


def _extract_estimator_state(
    estimator: Any,
) -> tuple[dict[str, Any], dict[str, NDArray[Any]]]:
    """Extract JSON-safe attributes and NumPy arrays from a fitted estimator."""
    json_state: dict[str, Any] = {}
    arrays: dict[str, NDArray[Any]] = {}

    for attr_name, value in vars(estimator).items():
        if not attr_name.endswith("_"):
            continue
        if attr_name == "tree_":
            json_state[attr_name] = _serialize_tree_node(value)
        elif attr_name == "estimators_":
            sub_states: list[dict[str, Any]] = []
            for idx, sub in enumerate(value):
                sub_state, sub_arrays = _extract_estimator_state(sub)
                prefix = f"est_{idx}_"
                prefixed_state: dict[str, Any] = {"__sub_class__": type(sub).__name__}
                for s_key, s_val in sub_state.items():
                    if isinstance(s_val, Mapping) and "__npz__" in s_val:
                        new_key = prefix + s_val["__npz__"]
                        arrays[new_key] = sub_arrays[s_val["__npz__"]]
                        prefixed_state[s_key] = {"__npz__": new_key}
                    elif isinstance(s_val, Mapping) and "__npz_list__" in s_val:
                        new_keys = []
                        for k in s_val["__npz_list__"]:
                            nk = prefix + k
                            arrays[nk] = sub_arrays[k]
                            new_keys.append(nk)
                        prefixed_state[s_key] = {"__npz_list__": new_keys}
                    else:
                        prefixed_state[s_key] = s_val
                sub_states.append(prefixed_state)
            json_state[attr_name] = sub_states
        elif isinstance(value, np.ndarray):
            key = f"attr_{attr_name}"
            arrays[key] = value
            json_state[attr_name] = {"__npz__": key}
        elif isinstance(value, list) and all(
            isinstance(item, np.ndarray) for item in value
        ):
            keys = []
            for idx, item in enumerate(value):
                key = f"attr_{attr_name}_{idx}"
                arrays[key] = item
                keys.append(key)
            json_state[attr_name] = {"__npz_list__": keys}
        elif isinstance(value, (np.integer, int)):
            json_state[attr_name] = int(value)
        elif isinstance(value, (np.floating, float)):
            json_state[attr_name] = float(value)
        elif isinstance(value, (np.bool_, bool)):
            json_state[attr_name] = bool(value)
        elif isinstance(value, list):
            json_state[attr_name] = [
                float(x) if isinstance(x, (np.floating, float)) else x for x in value
            ]
        else:
            json_state[attr_name] = value

    return json_state, arrays


def _restore_estimator_state(
    model_name: str,
    hyperparameters: Mapping[str, Any],
    json_state: Mapping[str, Any],
    arrays: Mapping[str, NDArray[Any]],
) -> Any:
    """Instantiate a student estimator and restore its fitted ``*_`` attributes."""
    estimator = create_student_algorithm(model_name, **dict(hyperparameters))
    for attr_name, value in json_state.items():
        if attr_name == "tree_":
            setattr(estimator, attr_name, _deserialize_tree_node(value))
        elif isinstance(value, Mapping) and "__npz__" in value:
            setattr(estimator, attr_name, np.array(arrays[value["__npz__"]], copy=True))
        elif isinstance(value, Mapping) and "__npz_list__" in value:
            restored = [
                np.array(arrays[key], copy=True) for key in value["__npz_list__"]
            ]
            setattr(estimator, attr_name, restored)
        elif attr_name == "estimators_":
            sub_estimators = []
            for sub_state in value:
                sub_class = (
                    sub_state.get("__sub_class__")
                    if isinstance(sub_state, Mapping)
                    else None
                )
                filtered_state = {
                    k: v for k, v in sub_state.items() if k != "__sub_class__"
                }
                if sub_class == "_RFClassificationTree":
                    from dsm_project.algorithms.student.ensembles import (
                        _RFClassificationTree,
                    )

                    sub_est = _RFClassificationTree(
                        max_depth=None,
                        min_samples_split=2,
                        min_samples_leaf=1,
                        n_subfeatures=1,
                        rng=np.random.default_rng(0),
                    )
                    for s_attr, s_val in filtered_state.items():
                        if s_attr == "tree_":
                            setattr(sub_est, s_attr, _deserialize_tree_node(s_val))
                        elif isinstance(s_val, Mapping) and "__npz__" in s_val:
                            setattr(
                                sub_est,
                                s_attr,
                                np.array(arrays[s_val["__npz__"]], copy=True),
                            )
                        else:
                            setattr(sub_est, s_attr, s_val)
                else:
                    sub_est = _restore_estimator_state(
                        "decision_tree_regressor", {}, filtered_state, arrays
                    )
                sub_estimators.append(sub_est)
            setattr(estimator, attr_name, sub_estimators)
        else:
            setattr(estimator, attr_name, value)
    return estimator


def compute_reference_stats(
    features: NDArray[np.float64],
    feature_names: Sequence[str],
) -> dict[str, dict[str, float]]:
    """Compute per-feature training summary statistics for drift monitoring.

    Parameters
    ----------
    features
        Two-dimensional unstandardized training matrix of shape
        ``(n_samples, n_features)``.
    feature_names
        Ordered sequence of feature column names matching ``features.shape[1]``.

    Returns
    -------
    dict[str, dict[str, float]]
        Mapping from each feature name to ``mean``, ``std``, ``min``, ``max``,
        ``q25``, ``median``, and ``q75``.
    """
    stats: dict[str, dict[str, float]] = {}
    for idx, name in enumerate(feature_names):
        col = np.asarray(features[:, idx], dtype=float)
        stats[str(name)] = {
            "mean": float(np.mean(col)),
            "std": float(np.std(col)),
            "min": float(np.min(col)),
            "max": float(np.max(col)),
            "q25": float(np.quantile(col, 0.25)),
            "median": float(np.median(col)),
            "q75": float(np.quantile(col, 0.75)),
        }
    return stats


def _regression_metrics(
    y_true: NDArray[np.float64],
    y_pred: NDArray[np.float64],
) -> dict[str, float]:
    """Compute RMSE, MAE, and R-squared without external ML dependencies."""
    err = y_true - y_pred
    rmse = float(np.sqrt(np.mean(err * err)))
    mae = float(np.mean(np.abs(err)))
    ss_res = float(np.sum(err * err))
    centered = y_true - float(np.mean(y_true))
    ss_tot = float(np.sum(centered * centered))
    r2 = float(1.0 - ss_res / ss_tot) if ss_tot > 0.0 else 0.0
    return {"rmse_pp": rmse, "mae_pp": mae, "r2": r2}


def save_student_artifact_bundle(
    *,
    estimator: Any,
    model_name: str,
    task_name: str,
    feature_names: Sequence[str],
    scaler_mean: NDArray[np.float64],
    scaler_scale: NDArray[np.float64],
    q75_threshold: float,
    hyperparameters: Mapping[str, Any],
    reference_stats: Mapping[str, Mapping[str, float]],
    holdout_metrics: Mapping[str, float],
    data_provenance: Mapping[str, Any],
    output_dir: str | Path,
) -> Path:
    """Serialize a trained student estimator bundle to JSON and NPZ files.

    Parameters
    ----------
    estimator
        Fitted student estimator instance.
    model_name
        Registered key in ``STUDENT_ALGORITHMS``.
    task_name
        Task identifier (``"regression"`` or ``"classification"``).
    feature_names
        Ordered sequence of input feature names.
    scaler_mean
        Per-feature training mean vector.
    scaler_scale
        Per-feature training standard deviation vector.
    q75_threshold
        Train-only 75th percentile dissolution-rate threshold.
    hyperparameters
        Constructor hyperparameters used to instantiate ``estimator``.
    reference_stats
        Training-split per-feature summary statistics.
    holdout_metrics
        Grouped holdout evaluation metrics.
    data_provenance
        Source dataset path, split counts, and offline-fixture indicator.
    output_dir
        Target directory where ``manifest.json`` and ``weights.npz`` are written.

    Returns
    -------
    pathlib.Path
        Resolved output directory containing the saved bundle.
    """
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    mean_arr = np.asarray(scaler_mean, dtype=np.float64)
    scale_arr = np.asarray(scaler_scale, dtype=np.float64)
    if mean_arr.shape != (len(feature_names),) or scale_arr.shape != (
        len(feature_names),
    ):
        raise ValueError("scaler_mean and scaler_scale must match len(feature_names)")
    if not np.isfinite(mean_arr).all() or not np.isfinite(scale_arr).all():
        raise ValueError("scaler statistics must be finite")
    if np.any(scale_arr <= 0.0):
        raise ValueError("scaler_scale entries must be strictly positive")

    estimator_state, estimator_arrays = _extract_estimator_state(estimator)
    arrays_to_save: dict[str, NDArray[Any]] = {
        "scaler_mean": mean_arr,
        "scaler_scale": scale_arr,
        **estimator_arrays,
    }
    np.savez(out_path / "weights.npz", **arrays_to_save)

    manifest = {
        "schema_version": STUDENT_ARTIFACT_SCHEMA_VERSION,
        "created_at": datetime.now(tz=UTC).isoformat(),
        "model_name": str(model_name),
        "task_name": str(task_name),
        "feature_names": list(feature_names),
        "n_features": len(feature_names),
        "q75_threshold": float(q75_threshold),
        "hyperparameters": dict(hyperparameters),
        "reference_stats": {
            str(k): {str(mk): float(mv) for mk, mv in v.items()}
            for k, v in reference_stats.items()
        },
        "holdout_metrics": {str(k): float(v) for k, v in holdout_metrics.items()},
        "data_provenance": dict(data_provenance),
        "estimator_state": estimator_state,
        "python_version": platform.python_version(),
    }
    (out_path / "manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return out_path


def load_artifact_bundle(directory: str | Path) -> StudentArtifactBundle:
    """Load and validate a student artifact bundle from a directory.

    Parameters
    ----------
    directory
        Directory containing ``manifest.json`` and ``weights.npz``.

    Returns
    -------
    StudentArtifactBundle
        Validated bundle with reconstructed estimator, scaler vectors, and manifest.

    Raises
    ------
    FileNotFoundError
        If ``manifest.json`` or ``weights.npz`` is missing.
    ValueError
        If schema version, required manifest keys, or scaler arrays are invalid.
    """
    source = Path(directory)
    manifest_path = source / "manifest.json"
    weights_path = source / "weights.npz"
    if not manifest_path.is_file() or not weights_path.is_file():
        raise FileNotFoundError(f"Incomplete student artifact bundle: {source}")

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    required = {
        "schema_version",
        "model_name",
        "task_name",
        "feature_names",
        "q75_threshold",
        "hyperparameters",
        "reference_stats",
        "estimator_state",
    }
    missing = required - set(manifest)
    if missing:
        raise ValueError(f"Artifact manifest is missing keys: {sorted(missing)}")
    if manifest["schema_version"] != STUDENT_ARTIFACT_SCHEMA_VERSION:
        raise ValueError(
            f"Unsupported artifact schema_version: {manifest['schema_version']!r}"
        )

    feature_names = manifest["feature_names"]
    if not isinstance(feature_names, list) or len(feature_names) == 0:
        raise ValueError("manifest['feature_names'] must be a non-empty list")

    with np.load(weights_path, allow_pickle=False) as npz:
        arrays = {key: npz[key] for key in npz.files}

    if "scaler_mean" not in arrays or "scaler_scale" not in arrays:
        raise ValueError("weights.npz must contain scaler_mean and scaler_scale")

    scaler_mean = np.asarray(arrays["scaler_mean"], dtype=np.float64)
    scaler_scale = np.asarray(arrays["scaler_scale"], dtype=np.float64)
    expected_shape = (len(feature_names),)
    if scaler_mean.shape != expected_shape or scaler_scale.shape != expected_shape:
        raise ValueError("Scaler vector shapes do not match len(feature_names)")
    if not np.isfinite(scaler_mean).all() or not np.isfinite(scaler_scale).all():
        raise ValueError("Scaler vectors must contain only finite values")
    if np.any(scaler_scale <= 0.0):
        raise ValueError("scaler_scale entries must be strictly positive")

    estimator = _restore_estimator_state(
        model_name=str(manifest["model_name"]),
        hyperparameters=manifest["hyperparameters"],
        json_state=manifest["estimator_state"],
        arrays=arrays,
    )
    return StudentArtifactBundle(
        estimator=estimator,
        manifest=manifest,
        scaler_mean=scaler_mean,
        scaler_scale=scaler_scale,
    )


def _validate_inference_matrix(
    bundle: StudentArtifactBundle,
    features: pd.DataFrame | ArrayLike,
) -> NDArray[np.float64]:
    """Validate and order incoming inference features against ``bundle``."""
    feature_names: list[str] = list(bundle.manifest["feature_names"])
    if isinstance(features, pd.DataFrame):
        missing_cols = [col for col in feature_names if col not in features.columns]
        if missing_cols:
            raise ValueError(f"Missing required feature columns: {missing_cols}")
        array = np.ascontiguousarray(features[feature_names].to_numpy(dtype=np.float64))
    else:
        array = np.ascontiguousarray(np.asarray(features, dtype=np.float64))

    if array.ndim != 2 or array.shape[0] < 1:
        raise ValueError("features must be a non-empty 2D array")
    if array.shape[1] != len(feature_names):
        raise ValueError(
            f"Expected {len(feature_names)} features, received {array.shape[1]}"
        )
    if not np.isfinite(array).all():
        raise ValueError("features must contain only finite values (no NaN or inf)")
    return array


def predict_from_bundle(
    bundle: StudentArtifactBundle,
    features: pd.DataFrame | ArrayLike,
) -> dict[str, Any]:
    """Run standardized inference using a loaded ``StudentArtifactBundle``.

    Parameters
    ----------
    bundle
        Loaded and validated student artifact bundle.
    features
        Input observations as a ``DataFrame`` containing ``feature_names`` or a
        2D numeric array with columns ordered as ``bundle.manifest['feature_names']``.

    Returns
    -------
    dict[str, Any]
        Dictionary containing ``model_name``, ``q75_threshold``,
        ``predicted_dissolution_rate_pct``, and ``high_dissolution_risk`` flags.
    """
    array = _validate_inference_matrix(bundle, features)
    scaled = (array - bundle.scaler_mean) / bundle.scaler_scale
    raw_preds = np.asarray(bundle.estimator.predict(scaled), dtype=np.float64)
    q75 = float(bundle.manifest["q75_threshold"])
    if bundle.manifest["task_name"] == "classification":
        risk_flags = [int(round(val)) for val in raw_preds.tolist()]
        rates = (
            bundle.estimator.predict_proba(scaled)[:, 1].tolist()
            if hasattr(bundle.estimator, "predict_proba")
            else [float(v) for v in raw_preds.tolist()]
        )
    else:
        rates = [float(v) for v in raw_preds.tolist()]
        risk_flags = [int(v >= q75) for v in rates]

    return {
        "model_name": str(bundle.manifest["model_name"]),
        "q75_threshold": q75,
        "predicted_dissolution_rate_pct": rates,
        "high_dissolution_risk": risk_flags,
    }


def _is_fixture_path(path: Path) -> bool:
    """Return ``True`` when ``path`` resolves inside ``data/fixtures/``."""
    resolved = path.resolve()
    fixtures_root = DEFAULT_FIXTURE_BIBB_PATH.parent.resolve()
    if resolved.is_relative_to(fixtures_root):
        return True
    parts = [part.lower() for part in resolved.parts]
    return any(
        parts[idx] == "data" and parts[idx + 1] == "fixtures"
        for idx in range(len(parts) - 1)
    )


def build_and_save_student_artifact(
    *,
    output_dir: str | Path = Path("artifacts/student-bibb-ridge"),
    model_name: str = "ridge_regression",
    hyperparameters: Mapping[str, Any] | None = None,
    data_path: str | Path | None = None,
    is_offline_fixture: bool | None = None,
    test_fraction: float = 0.25,
    random_state: int = 438,
) -> tuple[StudentArtifactBundle, Path]:
    """Train a student estimator on BIBB DAZUBI data and save its artifact bundle.

    Uses ``data/local/bibb_dazubi_modeling_table.csv`` when present, falling
    back seamlessly to the committed structural CI fixture
    ``data/fixtures/bibb_dazubi_sample.csv``.

    Parameters
    ----------
    output_dir
        Target directory for ``manifest.json`` and ``weights.npz``.
    model_name
        Student estimator key in ``STUDENT_ALGORITHMS``.
    hyperparameters
        Optional constructor arguments for ``create_student_algorithm``.
        Defaults to ``{"alpha": 56.23}`` when ``model_name == "ridge_regression"``.
    data_path
        Optional explicit CSV path overriding local/fixture auto-detection.
    is_offline_fixture
        Optional explicit override for ``data_provenance["is_offline_fixture"]``.
        When ``None``, paths resolving inside ``data/fixtures/`` automatically
        record ``True``.
    test_fraction
        Grouped holdout occupation fraction.
    random_state
        Random seed for grouped train/test splitting.

    Returns
    -------
    tuple[StudentArtifactBundle, pathlib.Path]
        The reloaded bundle and output directory path.
    """
    if data_path is not None:
        source_path = Path(data_path)
        resolved_fixture_flag = (
            _is_fixture_path(source_path)
            if is_offline_fixture is None
            else bool(is_offline_fixture)
        )
    elif DEFAULT_LOCAL_BIBB_PATH.is_file():
        source_path = DEFAULT_LOCAL_BIBB_PATH
        resolved_fixture_flag = (
            False if is_offline_fixture is None else bool(is_offline_fixture)
        )
    elif DEFAULT_FIXTURE_BIBB_PATH.is_file():
        source_path = DEFAULT_FIXTURE_BIBB_PATH
        resolved_fixture_flag = (
            True if is_offline_fixture is None else bool(is_offline_fixture)
        )
    else:
        raise FileNotFoundError(
            "Neither local BIBB modeling table nor CI fixture was found."
        )

    frame = pd.read_csv(source_path, encoding="utf-8-sig")
    feature_names = list(PRE_OUTCOME_FEATURE_COLUMNS)
    train_idx, test_idx = assign_grouped_train_test_split(
        frame,
        group_column="occupation_name",
        test_fraction=test_fraction,
        random_state=random_state,
    )
    train_df = frame.iloc[train_idx].reset_index(drop=True)
    test_df = frame.iloc[test_idx].reset_index(drop=True)

    x_train = train_df[feature_names].to_numpy(dtype=np.float64)
    x_test = test_df[feature_names].to_numpy(dtype=np.float64)
    y_train = train_df[TARGET_COLUMN].to_numpy(dtype=np.float64)
    y_test = test_df[TARGET_COLUMN].to_numpy(dtype=np.float64)

    q75_threshold = float(np.quantile(y_train, 0.75))
    reference_stats = compute_reference_stats(x_train, feature_names)

    scaler_mean = x_train.mean(axis=0)
    raw_scale = x_train.std(axis=0)
    scaler_scale = np.where(raw_scale > 0.0, raw_scale, 1.0)

    x_train_scaled = (x_train - scaler_mean) / scaler_scale
    x_test_scaled = (x_test - scaler_mean) / scaler_scale

    params = (
        dict(hyperparameters)
        if hyperparameters is not None
        else ({"alpha": 56.23} if model_name == "ridge_regression" else {})
    )
    estimator = create_student_algorithm(model_name, **params)
    is_classifier = getattr(estimator, "_estimator_type", None) == "classifier"
    if is_classifier:
        y_train_fit = (y_train >= q75_threshold).astype(int)
        y_test_eval = (y_test >= q75_threshold).astype(int)
        estimator.fit(x_train_scaled, y_train_fit)
        y_pred_cls = np.asarray(estimator.predict(x_test_scaled), dtype=int)
        acc = float(np.mean(y_pred_cls == y_test_eval))
        pos_mask = y_test_eval == 1
        neg_mask = y_test_eval == 0
        tpr = float(np.mean(y_pred_cls[pos_mask] == 1)) if np.any(pos_mask) else 0.0
        tnr = float(np.mean(y_pred_cls[neg_mask] == 0)) if np.any(neg_mask) else 0.0
        holdout_metrics = {
            "accuracy": acc,
            "balanced_accuracy": 0.5 * (tpr + tnr),
        }
        task_name = "classification"
    else:
        estimator.fit(x_train_scaled, y_train)
        y_pred = np.asarray(estimator.predict(x_test_scaled), dtype=np.float64)
        holdout_metrics = _regression_metrics(y_test, y_pred)
        task_name = "regression"

    train_occs = int(train_df["occupation_name"].nunique())
    test_occs = int(test_df["occupation_name"].nunique())
    overlap = len(
        set(train_df["occupation_name"].unique())
        & set(test_df["occupation_name"].unique())
    )

    data_provenance = {
        "source_path": source_path.as_posix(),
        "is_offline_fixture": resolved_fixture_flag,
        "train_rows": int(len(train_df)),
        "test_rows": int(len(test_df)),
        "train_occupations": train_occs,
        "test_occupations": test_occs,
        "group_overlap": int(overlap),
        "split_random_state": int(random_state),
        "test_fraction": float(test_fraction),
    }

    saved_dir = save_student_artifact_bundle(
        estimator=estimator,
        model_name=model_name,
        task_name=task_name,
        feature_names=feature_names,
        scaler_mean=scaler_mean,
        scaler_scale=scaler_scale,
        q75_threshold=q75_threshold,
        hyperparameters=params,
        reference_stats=reference_stats,
        holdout_metrics=holdout_metrics,
        data_provenance=data_provenance,
        output_dir=output_dir,
    )
    bundle = load_artifact_bundle(saved_dir)
    return bundle, saved_dir
