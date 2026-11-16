#!/usr/bin/env python3
"""PLLSim GUI:  python3 pllsim_gui.py [diagram.json]"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "gui"))
from main import main  # noqa: E402

if __name__ == "__main__":      # worker processes re-import this file; only the parent opens the GUI
    main(sys.argv[1:])
