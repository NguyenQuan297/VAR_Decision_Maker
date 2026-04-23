"""
Download the SoccerNet-MVFouls dataset for VARS-v2.

Only fetches the MVFouls subset (multi-view foul classification). It does NOT
download:
  - Full 550h broadcast videos (action spotting)
  - Camera calibration data
  - Player tracking / jersey numbers
  - Standalone replay dataset

Usage:
    pip install -r requirements.txt
    cp .env.example .env   # then fill in SOCCERNET_PASSWORD
    python scripts/download_mvfouls.py

Safe to re-run: the SDK skips files that are already downloaded.
"""

import os
import sys
from pathlib import Path

from dotenv import load_dotenv
from SoccerNet.Downloader import SoccerNetDownloader


SPLITS = ["train", "valid", "test", "challenge"]


def main() -> int:
    # Locate .env explicitly (relative to repo root, not CWD).
    repo_root = Path(__file__).resolve().parent.parent
    env_path = repo_root / ".env"
    if env_path.exists():
        load_dotenv(env_path)
        print(f"[mvfouls] Loaded env from: {env_path}")
    else:
        print(f"[mvfouls] WARNING: {env_path} not found, relying on process env.", file=sys.stderr)

    raw_password = os.environ.get("SOCCERNET_PASSWORD", "")
    # Strip common copy-paste artifacts: surrounding quotes, whitespace, BOM.
    password = raw_password.strip().strip('"').strip("'").lstrip("﻿")

    if not password:
        print("ERROR: SOCCERNET_PASSWORD is empty. Fill it in .env.", file=sys.stderr)
        return 1

    # Diagnostic without leaking the secret.
    if password != raw_password:
        print(
            f"[mvfouls] NOTE: password was normalized "
            f"(raw_len={len(raw_password)} -> clean_len={len(password)}). "
            f"Check .env for quotes or trailing whitespace.",
            file=sys.stderr,
        )
    print(f"[mvfouls] Password loaded (length={len(password)}).")

    data_dir = Path(os.environ.get("SOCCERNET_DATA_DIR", "./data/SoccerNet")).resolve()
    data_dir.mkdir(parents=True, exist_ok=True)
    print(f"[mvfouls] Data directory: {data_dir}")
    print(f"[mvfouls] Splits: {SPLITS}")

    downloader = SoccerNetDownloader(LocalDirectory=str(data_dir))
    downloader.password = password

    # Try passing the password as a keyword arg too — some SDK versions
    # require it on downloadDataTask rather than the attribute.
    try:
        downloader.downloadDataTask(task="mvfouls", split=SPLITS, password=password)
    except TypeError:
        # Older SDK without the kwarg: fall back to attribute-only.
        downloader.downloadDataTask(task="mvfouls", split=SPLITS)

    print(f"[mvfouls] Done. Inspect the contents at: {data_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
