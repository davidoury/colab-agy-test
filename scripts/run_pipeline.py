#!/usr/bin/env python3
"""Thin CLI script entry point for running the EIA commodities panel ML pipeline."""

from __future__ import annotations

import sys
from pathlib import Path

# Allow running directly from repository root without prior editable install
REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from commodities_ml.cli import main

if __name__ == "__main__":
    raise SystemExit(main())
