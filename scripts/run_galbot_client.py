#!/usr/bin/env python3
"""Galbot G1 (galbot_one_golf) real-robot client for UNITAS FastAPI policy server."""

from __future__ import annotations

import sys
from pathlib import Path

_SRC = Path(__file__).resolve().parents[1] / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from unitas.inference.galbot_client.cli import main

if __name__ == "__main__":
    raise SystemExit(main())
