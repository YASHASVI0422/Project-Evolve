#!/usr/bin/env python3
"""Launch the Pygame desktop simulator.

    python scripts/run_gui.py
    python scripts/run_gui.py --chromosome results/ga/<run>/best_seed0.json --difficulty hard
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from evolve.gui.app import main  # noqa: E402

if __name__ == "__main__":
    sys.exit(main())
