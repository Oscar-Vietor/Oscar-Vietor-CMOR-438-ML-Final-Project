"""Download public Destatis EVAS 21211 Berufsbildungsstatistik files & provenance."""

from __future__ import annotations

import hashlib
import json
import os
import re
from datetime import UTC, datetime
from pathlib import Path
from urllib.parse import urljoin

import httpx

INDEX_URL = (
    "https://www.destatis.de/DE/Themen/Gesellschaft-Umwelt/"
    "Bildung-Forschung-Kultur/Berufliche-Bildung/_inhalt.html"
)
QUALITY_REPORT_URL = (
    "https://www.destatis.de/DE/Methoden/Qualitaet/Qualitaetsberichte/"
    "Bildung/berufliche-bildung.pdf?__blob=publicationFile&v=14"
)
GENESIS_REST_BASE = "https://genesis.destatis.de/genesisWS/rest/2020"
HEADERS = {
    "User-Agent": "RiceCMOR438Project/1.0 (owv1@rice.edu)",
    "Accept": "*/*",
}
OUT_DIR = Path("data/raw/de_destatis_21211")
_REPORT_RE = re.compile(
    r"statistischer-bericht-berufsbildungsstatistik-\d+\.xlsx",
    flags=re.IGNORECASE,
)


def extract_destatis_21211_urls(index_html: str) -> list[str]:
    """Extract official Statistische Berichte Berufsbildungsstatistik XLSX URLs.

    Parameters
    ----------
    index_html
        HTML source retrieved from Destatis's *Berufliche Bildung* portal page.

    Returns
    -------
    list[str]
        Sorted unique absolute URLs including discovered ``.xlsx`` reports and
        :data:`QUALITY_REPORT_URL`.
    """

    hrefs = re.findall(r"""href=["']([^"']+)["']""", index_html, flags=re.IGNORECASE)
    urls: set[str] = set()
    for href in hrefs:
        absolute = urljoin(INDEX_URL, href).replace("&amp;", "&")
        if _REPORT_RE.search(absolute):
            urls.add(absolute)
    urls.add(QUALITY_REPORT_URL)
    return sorted(urls)


def _download_public_reports(client: httpx.Client) -> list[dict[str, str | int]]:
    """Download public Destatis EVAS 21211 Excel reports and quality report PDF."""

    index_resp = client.get(INDEX_URL)
    index_resp.raise_for_status()
    (OUT_DIR / "destatis_berufliche_bildung_index.html").write_text(
        index_resp.text, encoding="utf-8"
    )

    records: list[dict[str, str | int]] = []
    for url in extract_destatis_21211_urls(index_resp.text):
        fname = url.split("?", maxsplit=1)[0].rsplit("/", maxsplit=1)[-1]
        resp = client.get(url)
        if resp.status_code == 200:
            dest = OUT_DIR / fname
            dest.write_bytes(resp.content)
            records.append(
                {
                    "filename": fname,
                    "url": url,
                    "bytes": len(resp.content),
                    "sha256": hashlib.sha256(resp.content).hexdigest(),
                    "status_code": resp.status_code,
                    "source_channel": "destatis_public_publication",
                }
            )
            print(f"Downloaded {fname} ({len(resp.content)} bytes)")
        else:
            print(f"Skipped {fname} (HTTP {resp.status_code})")
    return records


def _download_optional_genesis_tables(
    client: httpx.Client,
) -> list[dict[str, str | int]]:
    """Optionally download GENESIS-Online 21211-* ffcsv tables if credentials exist."""

    token = os.environ.get("DESTATIS_GENESIS_TOKEN", "").strip()
    user = os.environ.get("DESTATIS_GENESIS_USER", "").strip()
    password = os.environ.get("DESTATIS_GENESIS_PASSWORD", "").strip()

    if not token and not (user and password):
        print(
            "Skipping GENESIS-Online REST API (21211-*) pull: "
            "no DESTATIS_GENESIS_TOKEN or user/password configured."
        )
        return []

    auth_headers = (
        {"username": token, "password": ""}
        if token
        else {"username": user, "password": password}
    )
    records: list[dict[str, str | int]] = []
    for table_code in ("21211-0001", "21211-0002", "21211-0003"):
        resp = client.post(
            f"{GENESIS_REST_BASE}/data/tablefile",
            headers=auth_headers,
            data={"name": table_code, "format": "ffcsv", "language": "de"},
        )
        if resp.status_code == 200 and resp.content:
            fname = f"genesis_{table_code}_ffcsv.csv"
            (OUT_DIR / fname).write_bytes(resp.content)
            records.append(
                {
                    "filename": fname,
                    "url": f"{GENESIS_REST_BASE}/data/tablefile?name={table_code}",
                    "bytes": len(resp.content),
                    "sha256": hashlib.sha256(resp.content).hexdigest(),
                    "status_code": resp.status_code,
                    "source_channel": "genesis_rest_2020",
                }
            )
            print(f"Downloaded {fname} ({len(resp.content)} bytes)")
        else:
            print(f"Skipped GENESIS {table_code} (HTTP {resp.status_code})")
    return records


def main() -> None:
    """Download public Destatis EVAS 21211 files and record ``provenance.json``.

    Notes
    -----
    Saves downloaded reports locally into git-ignored ``data/raw/de_destatis_21211/``
    and optionally pulls GENESIS-Online tables when environment credentials
    are provided.
    """

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with httpx.Client(headers=HEADERS, timeout=60.0, follow_redirects=True) as client:
        records = _download_public_reports(client)
        records.extend(_download_optional_genesis_tables(client))

    manifest = {
        "retrieved_at_utc": datetime.now(UTC).isoformat(),
        "source_url": INDEX_URL,
        "genesis_rest_base": GENESIS_REST_BASE,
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
