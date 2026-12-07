"""Start the FastAPI prediction service for an approved artifact bundle."""

from __future__ import annotations

import argparse

import uvicorn

from dsm_project.monitoring import configure_logging
from dsm_project.service import create_app


def build_parser() -> argparse.ArgumentParser:
    """Create the CLI argument parser for starting the FastAPI service.

    Returns
    -------
    argparse.ArgumentParser
        Configured CLI parser.
    """
    parser = argparse.ArgumentParser(
        prog="serve_api",
        description=(
            "Serve a validated student or reference model artifact via FastAPI."
        ),
    )
    parser.add_argument(
        "--artifact",
        default="artifacts/student-bibb-ridge",
        help="Path to the model artifact directory.",
    )
    parser.add_argument(
        "--host",
        default="127.0.0.1",
        help="Bind host address.",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=8000,
        help="Bind TCP port.",
    )
    parser.add_argument(
        "--audit-log",
        default=None,
        help="Optional JSONL file path for prediction and drift audit records.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """Configure structured logging, create the FastAPI app, and run Uvicorn.

    Parameters
    ----------
    argv
        Optional argument vector for testing.

    Returns
    -------
    int
        Process exit code (``0`` on clean shutdown).
    """
    args = build_parser().parse_args(argv)
    configure_logging()
    app = create_app(args.artifact, audit_log_path=args.audit_log)
    uvicorn.run(app, host=args.host, port=args.port)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
