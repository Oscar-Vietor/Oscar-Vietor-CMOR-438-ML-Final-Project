"""Download BLS Union Membership (lu) flat files and record provenance."""

from __future__ import annotations

import hashlib
import json
import re
from datetime import UTC, datetime
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen

BASE_URL = "https://download.bls.gov/pub/time.series/lu/"
HEADERS = {
    "User-Agent": "RiceCMOR438Project/1.0 (owv1@rice.edu)",
    "Accept": "*/*",
}
OUT_DIR = Path("data/raw/us_unions")


def fetch_bytes(url: str, timeout: int) -> tuple[int, bytes]:
    """Fetch raw bytes and HTTP status code from a BLS URL.

    Parameters
    ----------
    url
        Target BLS URL requested with project ``User-Agent`` :data:`HEADERS`.
    timeout
        Socket read timeout in seconds.

    Returns
    -------
    tuple[int, bytes]
        HTTP status code and payload bytes (empty on HTTP errors).
    """

    request = Request(url, headers=HEADERS)
    try:
        with urlopen(request, timeout=timeout) as response:
            return int(response.status), response.read()
    except HTTPError as error:
        return int(error.code), b""


def extract_candidate_filenames(index_html: str) -> list[str]:
    """Extract flat-file names from the BLS directory listing HTML.

    Parameters
    ----------
    index_html
        HTML index retrieved from ``https://download.bls.gov/pub/time.series/lu/``.

    Returns
    -------
    list[str]
        Sorted list of candidate ``lu.*`` filenames excluding navigation links.
    """

    hrefs = re.findall(r"""href=["']([^"']+)["']""", index_html, flags=re.IGNORECASE)
    candidates = {
        href.split("/")[-1]
        for href in hrefs
        if not href.endswith("/")
        and not href.startswith(("?", "#", "http:", "https:", "mailto:"))
    }
    return sorted(name for name in candidates if name and not name.startswith("."))


def main() -> None:
    """Download BLS ``lu`` flat files into ``data/raw/us_unions`` and log manifest.

    Raises
    ------
    RuntimeError
        If the BLS ``lu`` index listing does not return HTTP 200.
    """

    OUT_DIR.mkdir(parents=True, exist_ok=True)

    status, index_bytes = fetch_bytes(BASE_URL, timeout=30)
    if status != 200:
        raise RuntimeError(f"Failed to fetch {BASE_URL} (HTTP {status})")

    index_html = index_bytes.decode("utf-8", errors="replace")
    (OUT_DIR / "lu_index.html").write_text(index_html, encoding="utf-8")

    candidates = extract_candidate_filenames(index_html)
    records: list[dict[str, str | int]] = []

    for fname in candidates:
        url = f"{BASE_URL}{fname}"
        file_status, payload = fetch_bytes(url, timeout=60)
        if file_status == 200:
            dest = OUT_DIR / fname
            dest.write_bytes(payload)
            records.append(
                {
                    "filename": fname,
                    "url": url,
                    "bytes": len(payload),
                    "sha256": hashlib.sha256(payload).hexdigest(),
                    "status_code": file_status,
                }
            )
            print(f"Downloaded {fname} ({len(payload)} bytes)")
        else:
            print(f"Skipped {fname} (HTTP {file_status})")

    manifest = {
        "retrieved_at_utc": datetime.now(UTC).isoformat(),
        "source_url": BASE_URL,
        "user_agent": HEADERS["User-Agent"],
        "files": records,
    }
    (OUT_DIR / "provenance.json").write_text(
        json.dumps(manifest, indent=2),
        encoding="utf-8",
    )
    print(f"Done. Saved {len(records)} files to {OUT_DIR}")


if __name__ == "__main__":
    main()
