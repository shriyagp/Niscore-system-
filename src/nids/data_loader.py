"""
Loads the NSL-KDD dataset.

Downloads the four canonical NSL-KDD splits (KDDTrain+, KDDTrain+_20Percent,
KDDTest+, KDDTest-21) from a public mirror the first time they're needed,
caches them under data/raw/, and parses them with the correct 43-column
schema (41 features + class label + difficulty score — the raw files ship
with no header row).
"""

import urllib.request
from pathlib import Path

import pandas as pd

from nids.columns import ALL_COLUMNS
from nids.config import DOWNLOAD_URLS, RAW_FILES
from nids.utils.logger import get_logger

log = get_logger(__name__)


def _ensure_downloaded(key: str) -> Path:
    path = RAW_FILES[key]
    if path.exists() and path.stat().st_size > 0:
        return path
    url = DOWNLOAD_URLS[key]
    log.info(f"Downloading {key} from {url} ...")
    path.parent.mkdir(parents=True, exist_ok=True)
    urllib.request.urlretrieve(url, path)
    log.info(f"Saved -> {path} ({path.stat().st_size / 1024:.0f} KB)")
    return path


def load_split(key: str) -> pd.DataFrame:
    """Load one NSL-KDD split by key: train_full | train_20pct | test_std | test_21."""
    path = _ensure_downloaded(key)
    df = pd.read_csv(path, header=None, names=ALL_COLUMNS)
    log.info(f"Loaded {key}: {df.shape[0]} rows x {df.shape[1]} cols")
    return df


def load_all() -> dict:
    """Load every split at once. Returns a dict of DataFrames keyed as in RAW_FILES."""
    return {key: load_split(key) for key in RAW_FILES}


if __name__ == "__main__":
    data = load_all()
    for k, v in data.items():
        print(f"{k:12s}: {v.shape}")
