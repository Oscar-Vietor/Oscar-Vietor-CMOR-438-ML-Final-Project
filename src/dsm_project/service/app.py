"""FastAPI boundary for an approved student or reference model artifact."""

from __future__ import annotations

import logging
import math
from pathlib import Path
from typing import Any
from uuid import uuid4

import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, ConfigDict, Field, model_validator

from dsm_project import __version__
from dsm_project.artifacts import (
    StudentArtifactBundle,
    load_artifact_bundle,
    load_bundle,
    predict_from_bundle,
)
from dsm_project.monitoring.drift import (
    PredictionAuditLogger,
    evaluate_feature_drift,
)

LOGGER = logging.getLogger("dsm_project.service")


class PredictionRequest(BaseModel):
    """Validated numerical rows or named feature records for inference."""

    model_config = ConfigDict(extra="forbid")

    rows: list[list[float]] | None = Field(default=None, min_length=1, max_length=1_000)
    records: list[dict[str, float]] | None = Field(
        default=None, min_length=1, max_length=1_000
    )
    record: dict[str, float] | None = Field(default=None)

    @model_validator(mode="after")
    def _validate_payload_mode(self) -> PredictionRequest:
        """Ensure exactly one payload mode is provided."""
        provided = [
            name
            for name, val in (
                ("rows", self.rows),
                ("records", self.records),
                ("record", self.record),
            )
            if val is not None
        ]
        if len(provided) != 1:
            raise ValueError(
                "Provide exactly one of 'rows', 'records', or 'record' in request body"
            )
        return self


class PredictionResponse(BaseModel):
    """Predictions tied to one traceable request and artifact."""

    request_id: str
    model_name: str
    predictions: list[Any]
    predicted_dissolution_rate_pct: list[float]
    high_dissolution_risk: list[int]
    q75_threshold: float | None = None
    data_provenance: dict[str, Any] = Field(default_factory=dict)


class DriftCheckRequest(BaseModel):
    """Batch feature payload for feature-drift and missingness evaluation."""

    model_config = ConfigDict(extra="forbid")

    rows: list[list[float | None]] | None = Field(
        default=None, min_length=1, max_length=5_000
    )
    records: list[dict[str, float | None]] | None = Field(
        default=None, min_length=1, max_length=5_000
    )
    z_threshold: float = Field(default=2.0, gt=0.0)
    psi_threshold: float = Field(default=0.2, gt=0.0)
    nan_threshold: float = Field(default=0.05, ge=0.0, le=1.0)

    @model_validator(mode="after")
    def _validate_drift_mode(self) -> DriftCheckRequest:
        """Ensure exactly one of ``rows`` or ``records`` is provided."""
        if (self.rows is None) == (self.records is None):
            raise ValueError("Provide exactly one of 'rows' or 'records'")
        return self


def _load_any_bundle(
    artifact_directory: str | Path,
) -> tuple[bool, StudentArtifactBundle | Any]:
    """Load either a portable StudentArtifactBundle or a legacy ModelBundle."""
    source = Path(artifact_directory)
    if (source / "manifest.json").is_file() and (source / "weights.npz").is_file():
        return True, load_artifact_bundle(source)
    return False, load_bundle(source)


def create_app(
    artifact_directory: str | Path,
    *,
    audit_log_path: str | Path | None = None,
) -> FastAPI:
    """Create a FastAPI service pinned to one validated model artifact bundle.

    Parameters
    ----------
    artifact_directory
        Directory containing either a student artifact bundle
        (``manifest.json`` + ``weights.npz``) or a legacy ``ModelBundle``
        (``model.joblib`` + ``metadata.json``).

    Returns
    -------
    fastapi.FastAPI
        Configured FastAPI application instance.

    Raises
    ------
    FileNotFoundError
        If ``artifact_directory`` does not contain a complete model bundle.
    """
    is_student, bundle = _load_any_bundle(artifact_directory)
    metadata = bundle.manifest if is_student else bundle.metadata
    feature_names = tuple(metadata["feature_names"])
    q75_threshold = (
        float(metadata["q75_threshold"]) if "q75_threshold" in metadata else None
    )
    provenance = dict(metadata.get("data_provenance", metadata.get("dataset", {})))
    is_offline_fixture = bool(provenance.get("is_offline_fixture", False))

    app = FastAPI(title="BIBB Dual-Apprenticeship Dissolution API", version=__version__)
    app.state.bundle = bundle
    app.state.is_student_bundle = is_student
    audit_logger = (
        PredictionAuditLogger(audit_log_path) if audit_log_path is not None else None
    )

    @app.get("/", response_class=HTMLResponse)
    def analytical_client() -> str:
        """Return the bounded demonstration client shipped with the package."""
        page = Path(__file__).parent / "static" / "index.html"
        return page.read_text(encoding="utf-8")

    @app.get("/health")
    def health() -> dict[str, Any]:
        """Return service health, loaded model identity, and feature contract."""
        return {
            "status": "ok",
            "model": str(metadata["model_name"]),
            "schema_version": metadata["schema_version"],
            "n_features": len(feature_names),
            "q75_threshold": q75_threshold,
            "is_offline_fixture": is_offline_fixture,
        }

    @app.get("/model")
    def model_metadata() -> dict[str, Any]:
        """Return the loaded artifact manifest or metadata dictionary."""
        return dict(metadata)

    @app.post("/predict", response_model=PredictionResponse)
    def predict(request: PredictionRequest) -> PredictionResponse:
        """Validate input payloads and return model predictions."""
        if request.rows is not None:
            if any(len(row) != len(feature_names) for row in request.rows):
                raise HTTPException(
                    status_code=422,
                    detail=f"Every row must contain {len(feature_names)} features",
                )
            if any(not math.isfinite(val) for row in request.rows for val in row):
                raise HTTPException(
                    status_code=422,
                    detail="All feature values must be finite (no NaN or inf)",
                )
            if is_student and any(
                val < 0.0 or val > 100.0 for row in request.rows for val in row
            ):
                raise HTTPException(
                    status_code=422,
                    detail="All percentage feature values must be in [0.0, 100.0]",
                )
            frame = pd.DataFrame(request.rows, columns=feature_names)
        else:
            records = (
                request.records
                if request.records is not None
                else ([request.record] if request.record is not None else [])
            )
            expected_set = set(feature_names)
            for idx, rec in enumerate(records):
                rec_keys = set(rec.keys())
                missing = sorted(expected_set - rec_keys)
                unknown = sorted(rec_keys - expected_set)
                if missing or unknown:
                    raise HTTPException(
                        status_code=422,
                        detail=(
                            f"Record {idx} feature mismatch: "
                            f"missing={missing}, unknown={unknown}"
                        ),
                    )
                if any(not math.isfinite(val) for val in rec.values()):
                    raise HTTPException(
                        status_code=422,
                        detail="All feature values must be finite (no NaN or inf)",
                    )
                if is_student and any(val < 0.0 or val > 100.0 for val in rec.values()):
                    raise HTTPException(
                        status_code=422,
                        detail="All percentage feature values must be in [0.0, 100.0]",
                    )
            frame = pd.DataFrame(
                [[rec[col] for col in feature_names] for rec in records],
                columns=feature_names,
            )

        request_id = str(uuid4())
        if is_student:
            out = predict_from_bundle(bundle, frame)
            is_classification = bundle.manifest.get("task_name") == "classification"
            if is_classification:
                rates = [
                    max(0.0, min(1.0, float(v)))
                    for v in out["predicted_dissolution_rate_pct"]
                ]
                risk_flags = [int(f) for f in out["high_dissolution_risk"]]
            else:
                rates = [
                    max(0.0, min(100.0, float(v)))
                    for v in out["predicted_dissolution_rate_pct"]
                ]
                risk_flags = [
                    int(r >= q75_threshold) if q75_threshold is not None else int(f)
                    for r, f in zip(rates, out["high_dissolution_risk"], strict=True)
                ]
            predictions: list[Any] = rates
        else:
            raw_preds = bundle.estimator.predict(frame).tolist()
            predictions = raw_preds
            rates = [max(0.0, min(100.0, float(v))) for v in raw_preds]
            risk_flags = [
                int(v >= q75_threshold) if q75_threshold is not None else int(round(v))
                for v in rates
            ]

        LOGGER.info(
            "prediction completed",
            extra={
                "request_id": request_id,
                "model_name": metadata["model_name"],
                "row_count": len(frame),
            },
        )
        if audit_logger is not None and rates:
            audit_logger.log_prediction(
                request_id=request_id,
                model_name=str(metadata["model_name"]),
                row_count=len(frame),
                high_risk_count=sum(risk_flags),
                mean_predicted_rate_pct=sum(rates) / len(rates),
            )
        return PredictionResponse(
            request_id=request_id,
            model_name=str(metadata["model_name"]),
            predictions=predictions,
            predicted_dissolution_rate_pct=rates,
            high_dissolution_risk=risk_flags,
            q75_threshold=q75_threshold,
            data_provenance=provenance,
        )

    @app.post("/monitoring/drift")
    def monitoring_drift(request: DriftCheckRequest) -> dict[str, Any]:
        """Evaluate batch feature drift against the artifact's reference_stats."""
        reference_stats = metadata.get("reference_stats")
        if not reference_stats:
            raise HTTPException(
                status_code=400,
                detail="Loaded artifact does not include reference_stats",
            )
        if request.rows is not None:
            if any(len(row) != len(feature_names) for row in request.rows):
                raise HTTPException(
                    status_code=422,
                    detail=f"Every row must contain {len(feature_names)} features",
                )
            frame = pd.DataFrame(request.rows, columns=feature_names)
        else:
            records = request.records or []
            expected_set = set(feature_names)
            for idx, rec in enumerate(records):
                rec_keys = set(rec.keys())
                missing = sorted(expected_set - rec_keys)
                unknown = sorted(rec_keys - expected_set)
                if missing or unknown:
                    raise HTTPException(
                        status_code=422,
                        detail=(
                            f"Record {idx} feature mismatch: "
                            f"missing={missing}, unknown={unknown}"
                        ),
                    )
            frame = pd.DataFrame(
                [[rec[col] for col in feature_names] for rec in records],
                columns=feature_names,
            )

        report = evaluate_feature_drift(
            reference_stats,
            frame,
            z_threshold=request.z_threshold,
            psi_threshold=request.psi_threshold,
            nan_threshold=request.nan_threshold,
        )
        if audit_logger is not None:
            audit_logger.log_drift(
                model_name=str(metadata["model_name"]),
                drift_report=report,
            )
        return report

    return app
