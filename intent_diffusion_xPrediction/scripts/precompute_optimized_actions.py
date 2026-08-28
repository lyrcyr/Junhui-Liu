"""Backward-compatible entry point for the current action preprocessing."""

import os
import sys

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, PROJECT_ROOT)
os.chdir(PROJECT_ROOT)

from scripts.optimize_all_action_trajectories import main


if __name__ == "__main__":
    main()
