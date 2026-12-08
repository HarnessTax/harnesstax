"""Download the released runs into paper/data (or $HARNESSTAX_DATA).

    python fetch.py            the tables and per-call records (about 100 MB)
    python fetch.py --traces   also every run's archive (about 16 GB), which several analyses read (README.md)
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

from huggingface_hub import snapshot_download

sys.path.insert(0, str(Path(__file__).resolve().parent))
from harnesstax_paper.data import DATA  # noqa: E402

DATASET = os.environ.get("HARNESSTAX_DATASET", "melissapan/harnesstax")
TABLES = ["*.parquet", "*.csv", "*.csv.gz", "*.md", "SHA256SUMS", "percall/*", "regrades/**"]


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--traces", action="store_true", help="also download every run's archive")
    p.add_argument("--revision", help="a dataset revision (commit) to pin")
    args = p.parse_args()
    patterns = TABLES + (["traces/**"] if args.traces else [])
    path = snapshot_download(DATASET, repo_type="dataset", revision=args.revision, local_dir=DATA,
                             allow_patterns=patterns)
    print(f"Downloaded {DATASET} to {path}")


if __name__ == "__main__":
    main()
