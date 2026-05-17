"""Shared sys.path setup so test scripts can be run directly from the repo root.

Each test script imports this module first to ensure the project root is on
sys.path before importing project modules.
"""
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))
