#!/usr/bin/env bash
# Pre-downloads the NSL-KDD dataset into data/raw/ without training anything.
# (Training also does this automatically on first run — this script is just
# for CI caching / offline prep.)
set -euo pipefail
cd "$(dirname "$0")/.."
python3 -m nids.data_loader
