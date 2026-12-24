#!/usr/bin/env python3
"""Prepare CICAndMal2017 source-entity .npz dataset from Zeek conn.log files."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pgp_etd.preprocessing import build_cicandmal2017_npz


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build unified (capture, SrcIP) CICAndMal2017 .npz dataset from Zeek conn.log files."
    )
    parser.add_argument(
        "--raw-dir",
        type=Path,
        required=True,
        help="Root directory containing Malware/ and Normal/ subdirectories with Zeek conn.log files.",
    )
    parser.add_argument(
        "--out-path",
        type=Path,
        default=Path("data/cicandmal2017.npz"),
        help="Destination path for the compressed .npz file.",
    )
    args = parser.parse_args()

    meta = build_cicandmal2017_npz(args.raw_dir, args.out_path)
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
