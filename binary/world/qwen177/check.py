"""Mandatory CPU preflight in the existing job environment. No skipped tests."""
from pathlib import Path
import unittest

from .guard import versions


if __name__ == "__main__":
    versions()
    root = Path(__file__).resolve().parent
    suite = unittest.defaultTestLoader.discover(str(root), top_level_dir=str(root.parents[2]))
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    if not result.wasSuccessful() or result.skipped or not result.testsRun:
        raise SystemExit(1)
