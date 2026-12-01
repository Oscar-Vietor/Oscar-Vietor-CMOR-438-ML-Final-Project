"""Download German BIBB DAZUBI flat/Excel files and record provenance."""

from __future__ import annotations

import hashlib
import json
import re
from datetime import UTC, datetime
from pathlib import Path
from urllib.error import HTTPError
from urllib.parse import urljoin
from urllib.request import Request, urlopen

BASE_URL = "https://www.bibb.de/de/12129.php"
HEADERS = {
    "User-Agent": "RiceCMOR438Project/1.0 (owv1@rice.edu)",
    "Accept": "*/*",
}
OUT_DIR = Path("data/raw/de_bibb_dazubi")
_FILE_EXT_RE = re.compile(r"\.(?:xlsx?|csv|zip|pdf)$", flags=re.IGNORECASE)


def fetch_bytes(url: str, timeout: int) -> tuple[int, bytes]:
    """Fetch raw bytes and HTTP status code from a URL.

    Parameters
    ----------
    url
        Target HTTP/HTTPS URL to request using :data:`HEADERS`.
    timeout
        Socket read timeout in seconds.

    Returns
    -------
    tuple[int, bytes]
        HTTP status code and response payload bytes (empty on HTTP errors).
    """

    request = Request(url, headers=HEADERS)
    try:
        with urlopen(request, timeout=timeout) as response:
            return int(response.status), response.read()
    except HTTPError as error:
        return int(error.code), b""


def extract_dazubi_urls(index_html: str, base_url: str = BASE_URL) -> list[str]:
    """Extract unique downloadable DAZUBI Excel/CSV/ZIP/PDF URLs from BIBB HTML.

    Parameters
    ----------
    index_html
        HTML source retrieved from BIBB's DAZUBI landing page.
    base_url
        Base URL used to resolve relative hyperlinks.

    Returns
    -------
    list[str]
        Sorted list of unique absolute download URLs matching DAZUBI files.
    """

    hrefs = re.findall(r"""href=["']([^"']+)["']""", index_html, flags=re.IGNORECASE)
    urls: set[str] = set()
    for href in hrefs:
        absolute = urljoin(base_url, href)
        path_part = absolute.split("?", maxsplit=1)[0]
        if _FILE_EXT_RE.search(path_part) and "dazubi" in path_part.lower():
            urls.add(absolute)
    return sorted(urls)


def main() -> None:
    """Download BIBB DAZUBI files into ``data/raw/de_bibb_dazubi`` and log manifest.

    Raises
    ------
    RuntimeError
        If the BIBB landing page does not return HTTP 200.
    """

    OUT_DIR.mkdir(parents=True, exist_ok=True)

    status, index_bytes = fetch_bytes(BASE_URL, timeout=30)
    if status != 200:
        raise RuntimeError(f"Failed to fetch {BASE_URL} (HTTP {status})")

    index_html = index_bytes.decode("utf-8", errors="replace")
    (OUT_DIR / "dazubi_index.html").write_text(index_html, encoding="utf-8")

    urls = extract_dazubi_urls(index_html)
    records: list[dict[str, str | int]] = []

    for url in urls:
        fname = url.split("?", maxsplit=1)[0].rsplit("/", maxsplit=1)[-1]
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
