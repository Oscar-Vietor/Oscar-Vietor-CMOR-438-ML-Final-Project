"""Download public U.S. DOL Apprenticeship Data & Statistics sources & provenance."""

from __future__ import annotations

import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path

import httpx

HEADERS = {
    "User-Agent": "RiceCMOR438Project/1.0 (owv1@rice.edu)",
    "Accept": "text/html,application/json,*/*",
}
OUT_DIR = Path("data/raw/us_apprenticeship")

DOL_ETA_YEARS = tuple(range(2011, 2022))

APPRENTICESHIP_GOV_PAGES: dict[str, str] = {
    "apprenticeship_gov_data_and_statistics.html": (
        "https://www.apprenticeship.gov/data-and-statistics"
    ),
    "apprenticeship_gov_active_programs.html": (
        "https://www.apprenticeship.gov/data-and-statistics/active-programs"
    ),
    "apprenticeship_gov_apprentices_by_state.html": (
        "https://www.apprenticeship.gov/data-and-statistics/"
        "apprentices-by-state-dashboard"
    ),
    "apprenticeship_gov_grants_performance.html": (
        "https://www.apprenticeship.gov/data-and-statistics/"
        "apprenticeship-grants-performance-dashboard"
    ),
    "apprenticeship_gov_completion_rate.html": (
        "https://www.apprenticeship.gov/data-and-statistics/completion-rate-analysis"
    ),
    "OA_Grantee_Report_7.11.25.html": (
        "https://www.apprenticeship.gov/sites/default/files/"
        "OA_Grantee_Report_7.11.25.html"
    ),
}


def build_source_manifest() -> list[tuple[str, str, str]]:
    """Return ordered (filename, url, source_channel) targets for DOL pull."""
    targets: list[tuple[str, str, str]] = [
        (filename, url, "apprenticeship_gov_portal")
        for filename, url in APPRENTICESHIP_GOV_PAGES.items()
    ]
    for year in DOL_ETA_YEARS:
        targets.append(
            (
                f"dol_eta_apprenticeship_fy{year}.html",
                f"https://www.dol.gov/agencies/eta/apprenticeship/about/statistics/{year}",
                "dol_eta_annual_statistics",
            )
        )
    return targets


def pull_us_apprenticeship_sources(
    out_dir: Path | str = OUT_DIR,
) -> Path:
    """Download public U.S. DOL Apprenticeship pages and record provenance.json."""
    target_dir = Path(out_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    records: list[dict[str, str | int]] = []

    with httpx.Client(headers=HEADERS, follow_redirects=True, timeout=30.0) as client:
        for filename, url, channel in build_source_manifest():
            resp = client.get(url)
            resp.raise_for_status()
            dest = target_dir / filename
            dest.write_bytes(resp.content)
            records.append(
                {
                    "filename": filename,
                    "url": url,
                    "resolved_url": str(resp.url),
                    "bytes": len(resp.content),
                    "sha256": hashlib.sha256(resp.content).hexdigest(),
                    "status_code": resp.status_code,
                    "source_channel": channel,
                }
            )
            print(f"Downloaded {filename} ({len(resp.content)} bytes)")

    provenance = {
        "retrieved_at_utc": datetime.now(UTC).isoformat(),
        "primary_portal_url": "https://www.apprenticeship.gov/data-and-statistics",
        "historical_series_base": (
            "https://www.dol.gov/agencies/eta/apprenticeship/about/statistics/"
        ),
        "user_agent": HEADERS["User-Agent"],
        "files": records,
    }
    prov_path = target_dir / "provenance.json"
    prov_path.write_text(
        json.dumps(provenance, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(f"Wrote provenance metadata to {prov_path}")
    return prov_path


def main() -> None:
    """CLI entrypoint for downloading U.S. DOL apprenticeship data sources."""
    pull_us_apprenticeship_sources(OUT_DIR)


if __name__ == "__main__":
    main()
