FROM ghcr.io/astral-sh/uv:python3.12-bookworm-slim

WORKDIR /app
COPY pyproject.toml uv.lock README.md LICENSE ./
COPY src ./src
COPY configs ./configs
COPY scripts ./scripts
COPY data/fixtures ./data/fixtures
RUN uv sync --locked --no-dev
RUN uv run python scripts/build_student_artifact.py \
    --output-dir artifacts/student-bibb-ridge \
    --data-path data/fixtures/bibb_dazubi_sample.csv
RUN useradd --create-home --shell /bin/bash appuser && chown -R appuser:appuser /app
USER appuser

EXPOSE 8000
CMD ["uv", "run", "--no-sync", "python", "scripts/serve_api.py", "--artifact", "artifacts/student-bibb-ridge", "--host", "0.0.0.0", "--port", "8000"]
