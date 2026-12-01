"""Unsupervised examples with evidence appropriate to unlabeled fitting."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from dsm_project.config import ProjectConfig
from dsm_project.contracts import ProjectDataset, TaskKind


@dataclass(frozen=True)
class ClusteringResult:
    """Cluster assignments and internal plus optional audit evidence."""

    labels: NDArray[np.int64]
    silhouette: float
    stability_ari: float
    external_audit_ari: float | None
    cluster_centers_scaled: NDArray[np.float64]
    feature_names: tuple[str, ...]


@dataclass(frozen=True)
class RepresentationResult:
    """Low-dimensional coordinates and retained-variance evidence."""

    coordinates: NDArray[np.float64]
    explained_variance_ratio: NDArray[np.float64]
    components: NDArray[np.float64]
    feature_names: tuple[str, ...]


def _validated_unsupervised_features(dataset: ProjectDataset) -> pd.DataFrame:
    """Validate unsupervised task declaration, total-row exclusion, and finiteness."""

    task = dataset.tasks["unsupervised"]
    if task.kind is not TaskKind.UNSUPERVISED:
        raise ValueError("The declared task is not unsupervised")
    if (
        "is_total_row" in dataset.observations
        and dataset.observations["is_total_row"].astype(bool).any()
    ):
        raise ValueError(
            "Unsupervised features may not mix aggregate is_total_row rows "
            "with component rows"
        )
    features = dataset.observations.loc[:, task.feature_columns]
    if not np.isfinite(features.to_numpy(dtype=float)).all():
        raise ValueError("Unsupervised features contain missing or non-finite values")
    return features


def run_clustering_example(
    dataset: ProjectDataset,
    config: ProjectConfig,
    *,
    clusters: int = 3,
) -> ClusteringResult:
    """Fit clusters without labels and audit stability under another seed.

    Parameters
    ----------
    dataset
        Validated :class:`~dsm_project.contracts.ProjectDataset` containing the
        ``"unsupervised"`` task declaration without aggregate total rows.
    config
        Project configuration supplying ``split["random_state"]``.
    clusters
        Number of k-means clusters to fit.

    Returns
    -------
    ClusteringResult
        Cluster labels, silhouette score, multi-seed ARI stability, optional
        external audit ARI, and scaled cluster centroids.
    """

    features = _validated_unsupervised_features(dataset)
    task = dataset.tasks["unsupervised"]
    scaled = StandardScaler().fit_transform(features)
    seed = int(config.split.get("random_state", 438))
    first_model = KMeans(n_clusters=clusters, n_init=20, random_state=seed)
    first = first_model.fit_predict(scaled)
    second = KMeans(n_clusters=clusters, n_init=20, random_state=seed + 1).fit_predict(
        scaled
    )
    external = None
    if "cultivar" in dataset.observations:
        external = float(adjusted_rand_score(dataset.observations["cultivar"], first))
    return ClusteringResult(
        labels=np.asarray(first, dtype=np.int64),
        silhouette=float(silhouette_score(scaled, first)),
        stability_ari=float(adjusted_rand_score(first, second)),
        external_audit_ari=external,
        cluster_centers_scaled=np.asarray(first_model.cluster_centers_, dtype=float),
        feature_names=task.feature_columns,
    )


def run_pca_example(
    dataset: ProjectDataset,
    *,
    components: int = 2,
) -> RepresentationResult:
    """Fit a standardized PCA representation without outcome labels.

    Parameters
    ----------
    dataset
        Validated :class:`~dsm_project.contracts.ProjectDataset` containing the
        ``"unsupervised"`` task declaration without aggregate total rows.
    components
        Number of principal components to retain.

    Returns
    -------
    RepresentationResult
        Projected coordinates, explained variance ratios, principal component
        loadings, and feature names.
    """

    features = _validated_unsupervised_features(dataset)
    task = dataset.tasks["unsupervised"]
    pipeline = make_pipeline(StandardScaler(), PCA(n_components=components))
    coordinates = pipeline.fit_transform(features)
    pca = pipeline.named_steps["pca"]
    return RepresentationResult(
        coordinates=np.asarray(coordinates, dtype=float),
        explained_variance_ratio=np.asarray(pca.explained_variance_ratio_),
        components=np.asarray(pca.components_, dtype=float),
        feature_names=task.feature_columns,
    )
