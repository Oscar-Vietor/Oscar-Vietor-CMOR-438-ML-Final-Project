"""Verify the project environment and install the VS Code notebook kernel."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pandas as pd

from dsm_project.algorithms.registry import registered_student_algorithms
from dsm_project.config import load_config
from dsm_project.data import load_project_dataset
from dsm_project.data.bibb_modeling import PRE_OUTCOME_FEATURE_COLUMNS

KERNEL_NAME = "dsm-project"
KERNEL_DISPLAY_NAME = "DSM Project"
FIXTURE_BIBB_PATH = Path("data/fixtures/bibb_dazubi_sample.csv")


def main() -> None:
    """Verify source, example/student data boundaries, and register Jupyter kernel."""

    if sys.prefix == sys.base_prefix:
        raise RuntimeError(
            "Run this script through the project environment with "
            "`uv run python scripts/setup_project.py`."
        )
    import dsm_project

    source = Path(dsm_project.__file__).resolve()
    config = load_config("configs/example.toml")
    dataset = load_project_dataset(config)
    fixture_df = pd.read_csv(FIXTURE_BIBB_PATH)
    missing_cols = [
        col for col in PRE_OUTCOME_FEATURE_COLUMNS if col not in fixture_df.columns
    ]
    if missing_cols:
        raise RuntimeError(f"BIBB fixture missing expected columns: {missing_cols}")
    student_algos = registered_student_algorithms()

    subprocess.run(
        [
            sys.executable,
            "-m",
            "ipykernel",
            "install",
            "--prefix",
            sys.prefix,
            "--name",
            KERNEL_NAME,
            "--display-name",
            KERNEL_DISPLAY_NAME,
        ],
        check=True,
    )
    print(f"Verified package: {source}")
    print(f"Verified example dataset: {len(dataset.observations)} rows")
    print(
        f"Verified BIBB student fixture: {len(fixture_df)} rows, "
        f"{len(student_algos)} registered student algorithms"
    )
    print(
        "Project setup complete. Open a notebook in VS Code and select the "
        f"{KERNEL_DISPLAY_NAME!r} kernel."
    )


if __name__ == "__main__":
    main()
