"""Dataset loading and download utilities."""

from __future__ import annotations

import shutil
import ssl
import subprocess
import urllib.request
from pathlib import Path

import pandas as pd

from config import DATASET_PATH, DATASET_URL, DATA_DIR

FALLBACK_URLS = [
    DATASET_URL,
    "https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/main/data/Telco-Customer-Churn.csv",
]


def ensure_data_directory() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)


def _download_with_curl(url: str, destination: Path) -> None:
    curl = shutil.which("curl")
    if not curl:
        raise RuntimeError("curl not available")

    result = subprocess.run(
        [curl, "-k", "-L", "-o", str(destination), url],
        capture_output=True,
        text=True,
        check=False,
    )
    if result.returncode != 0 or not destination.exists() or destination.stat().st_size < 1000:
        raise RuntimeError(result.stderr or "curl download failed")


def _download_with_urllib(url: str, destination: Path) -> None:
    context = ssl.create_default_context()
    try:
        import certifi

        context.load_verify_locations(certifi.where())
    except ImportError:
        pass

    with urllib.request.urlopen(url, context=context, timeout=60) as response:
        destination.write_bytes(response.read())


def _download_with_requests(url: str, destination: Path) -> None:
    import requests

    response = requests.get(url, timeout=60, verify=True)
    response.raise_for_status()
    destination.write_bytes(response.content)


def download_dataset(
    url: str | None = None,
    destination: Path = DATASET_PATH,
) -> Path:
    """Download IBM Telco Customer Churn dataset if not present locally."""
    ensure_data_directory()
    if destination.exists() and destination.stat().st_size > 1000:
        return destination

    urls = [url] if url else FALLBACK_URLS
    last_error: Exception | None = None
    downloaders = [
        ("curl", _download_with_curl),
        ("requests", _download_with_requests),
        ("urllib", _download_with_urllib),
    ]

    for candidate in urls:
        if not candidate:
            continue
        print(f"Downloading dataset from {candidate} ...")
        for name, downloader in downloaders:
            try:
                downloader(candidate, destination)
                if destination.stat().st_size > 1000:
                    print(f"Dataset saved to {destination} (via {name})")
                    return destination
            except Exception as exc:
                last_error = exc
                if destination.exists():
                    destination.unlink(missing_ok=True)

    raise RuntimeError(
        "Could not download the Telco dataset automatically. "
        "Place Telco-Customer-Churn.csv in the data/ folder manually."
    ) from last_error


def load_raw_data(path: Path = DATASET_PATH) -> pd.DataFrame:
    """Load raw Telco churn dataset."""
    if not path.exists() or path.stat().st_size < 1000:
        download_dataset(destination=path)
    return pd.read_csv(path)
