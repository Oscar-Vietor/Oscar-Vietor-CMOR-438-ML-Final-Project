"""Feature drift, data-quality checks, and structured JSONL audit logging."""

from __future__ import annotations

import json
import math
from collections.abc import Mapping
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


def _finite_or_none(value: float) -> float | None:
    """Return ``value`` when finite, or ``None`` for strict JSON serialization."""
    return float(value) if math.isfinite(value) else None


def _quartile_psi(
    finite_vals: np.ndarray,
    *,
    q25: float,
    median: float,
    q75: float,
) -> float:
    """Compute 4-bin Population Stability Index against training quartiles."""
    if finite_vals.size == 0:
        return float("inf")
    edges = np.array([-np.inf, q25, median, q75, np.inf], dtype=np.float64)
    if np.any(np.diff(edges[1:-1]) <= 0.0):
        return 0.0
    counts = np.array(
        [
            np.sum(finite_vals <= q25),
            np.sum((finite_vals > q25) & (finite_vals <= median)),
            np.sum((finite_vals > median) & (finite_vals <= q75)),
            np.sum(finite_vals > q75),
        ],
        dtype=np.float64,
    )
    actual = np.clip(counts / float(finite_vals.size), 1e-6, 1.0)
    actual = actual / float(np.sum(actual))
    expected = np.full(4, 0.25, dtype=np.float64)
    return float(np.sum((actual - expected) * np.log(actual / expected)))


def evaluate_feature_drift(
    reference_stats: Mapping[str, Mapping[str, float]],
    incoming_df: pd.DataFrame,
    *,
    z_threshold: float = 2.0,
    psi_threshold: float = 0.2,
    nan_threshold: float = 0.05,
) -> dict[str, Any]:
    """Evaluate per-feature drift and data quality against training reference stats.

    Parameters
    ----------
    reference_stats
        Mapping from each feature name to training statistics (``mean``,
        ``std``, ``min``, ``max``, and optionally ``q25``, ``median``, ``q75``).
    incoming_df
        Incoming batch DataFrame containing all features in ``reference_stats``.
    z_threshold
        Standardized mean-shift threshold triggering ``"alert"``.
    psi_threshold
        Quartile PSI threshold triggering ``"alert"``.
    nan_threshold
        Missing/non-finite fraction threshold triggering ``"alert"``.

    Returns
    -------
    dict[str, Any]
        Structured drift report with overall ``status`` (``"ok"``,
        ``"warning"``, or ``"alert"``), ``n_rows``, ``thresholds``,
        per-feature diagnostics, ``alerts``, and ``warnings``.

    Raises
    ------
    ValueError
        If ``reference_stats`` is empty, ``incoming_df`` is empty, thresholds
        are invalid, or required feature columns are missing.
    """
    if not reference_stats:
        raise ValueError("reference_stats must be non-empty")
    if incoming_df.empty:
        raise ValueError("incoming_df must contain at least one row")
    if z_threshold <= 0.0 or psi_threshold <= 0.0 or not (0.0 <= nan_threshold <= 1.0):
        raise ValueError("Invalid drift thresholds")

    missing_cols = [col for col in reference_stats if col not in incoming_df.columns]
    if missing_cols:
        raise ValueError(f"incoming_df is missing required columns: {missing_cols}")

    feature_reports: dict[str, dict[str, Any]] = {}
    alerts: list[str] = []
    warnings: list[str] = []

    for col, ref in reference_stats.items():
        raw_series = pd.to_numeric(incoming_df[col], errors="coerce")
        arr = raw_series.to_numpy(dtype=np.float64)
        finite_mask = np.isfinite(arr)
        missing_rate = float(1.0 - np.mean(finite_mask))
        finite_vals = arr[finite_mask]

        ref_mean = float(ref["mean"])
        ref_std = float(ref["std"])
        ref_min = float(ref["min"])
        ref_max = float(ref["max"])
        ref_q25 = float(ref.get("q25", ref_mean - 0.674 * ref_std))
        ref_median = float(ref.get("median", ref_mean))
        ref_q75 = float(ref.get("q75", ref_mean + 0.674 * ref_std))

        if finite_vals.size > 0:
            inc_mean = float(np.mean(finite_vals))
            inc_std = float(np.std(finite_vals))
            inc_min = float(np.min(finite_vals))
            inc_max = float(np.max(finite_vals))
            if ref_std > 0.0:
                z_score = float(abs(inc_mean - ref_mean) / ref_std)
                variance_ratio = float((inc_std**2) / (ref_std**2))
            else:
                z_score = 0.0 if inc_mean == ref_mean else float("inf")
                variance_ratio = 1.0
            out_of_range_rate = float(
                np.mean((finite_vals < ref_min) | (finite_vals > ref_max))
            )
            psi = _quartile_psi(
                finite_vals, q25=ref_q25, median=ref_median, q75=ref_q75
            )
        else:
            inc_mean = float("nan")
            inc_std = float("nan")
            inc_min = float("nan")
            inc_max = float("nan")
            z_score = float("inf")
            variance_ratio = float("nan")
            out_of_range_rate = 1.0
            psi = float("inf")

        if (
            missing_rate > nan_threshold
            or z_score >= z_threshold
            or psi >= psi_threshold
            or out_of_range_rate > 0.10
        ):
            feat_status = "alert"
            alerts.append(col)
        elif (
            missing_rate > 0.0
            or z_score >= 0.5 * z_threshold
            or psi >= 0.5 * psi_threshold
            or out_of_range_rate > 0.0
        ):
            feat_status = "warning"
            warnings.append(col)
        else:
            feat_status = "ok"

        feature_reports[col] = {
            "status": feat_status,
            "incoming_mean": _finite_or_none(inc_mean),
            "incoming_std": _finite_or_none(inc_std),
            "incoming_min": _finite_or_none(inc_min),
            "incoming_max": _finite_or_none(inc_max),
            "reference_mean": _finite_or_none(ref_mean),
            "reference_std": _finite_or_none(ref_std),
            "z_score": _finite_or_none(z_score),
            "variance_ratio": _finite_or_none(variance_ratio),
            "out_of_range_rate": _finite_or_none(out_of_range_rate),
            "missing_rate": _finite_or_none(missing_rate),
            "psi": _finite_or_none(psi),
        }

    overall_status = "alert" if alerts else ("warning" if warnings else "ok")
    return {
        "status": overall_status,
        "n_rows": int(len(incoming_df)),
        "thresholds": {
            "z_threshold": float(z_threshold),
            "psi_threshold": float(psi_threshold),
            "nan_threshold": float(nan_threshold),
        },
        "features": feature_reports,
        "alerts": alerts,
        "warnings": warnings,
    }


class PredictionAuditLogger:
    """Append structured JSONL prediction and drift audit records."""

    def __init__(self, log_path: str | Path) -> None:
        self.log_path = Path(log_path)

    def _append(self, record: Mapping[str, Any]) -> None:
        """Append one JSON line to ``self.log_path``."""
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        with self.log_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(dict(record), sort_keys=True) + "\n")

    def log_prediction(
        self,
        *,
        request_id: str,
        model_name: str,
        row_count: int,
        high_risk_count: int,
        mean_predicted_rate_pct: float,
    ) -> None:
        """Record summary statistics for one inference request."""
        self._append(
            {
                "timestamp": datetime.now(tz=UTC).isoformat(),
                "event_type": "prediction",
                "request_id": request_id,
                "model_name": model_name,
                "row_count": int(row_count),
                "high_risk_count": int(high_risk_count),
                "mean_predicted_rate_pct": float(mean_predicted_rate_pct),
            }
        )

    def log_drift(
        self,
        *,
        model_name: str,
        drift_report: Mapping[str, Any],
    ) -> None:
        """Record summary status for one feature-drift evaluation."""
        self._append(
            {
                "timestamp": datetime.now(tz=UTC).isoformat(),
                "event_type": "drift_check",
                "model_name": model_name,
                "status": drift_report["status"],
                "n_rows": int(drift_report["n_rows"]),
                "alerts": list(drift_report["alerts"]),
                "warnings": list(drift_report["warnings"]),
            }
        )

    def read_records(self) -> list[dict[str, Any]]:
        """Read all JSONL audit records currently persisted on disk."""
        if not self.log_path.is_file():
            return []
        lines = self.log_path.read_text(encoding="utf-8").splitlines()
        return [json.loads(line) for line in lines if line.strip()]
