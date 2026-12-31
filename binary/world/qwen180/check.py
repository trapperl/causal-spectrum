"""Offline preflight. All decoder, control and correction suites must run."""
from pathlib import Path
import unittest

from .guard import versions


if __name__ == "__main__":
    versions()
    folder = Path(__file__).resolve().parent
    suite = unittest.TestSuite()
    for package in ("qwen177", "qwen178", "qwen179", "qwen180"):
        tests = unittest.TestLoader().discover(str(folder.parent / package),
                                               top_level_dir=str(folder.parents[2]))
        if not tests.countTestCases():
            raise SystemExit("no tests discovered for " + package)
        suite.addTests(tests)
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    if not result.wasSuccessful() or result.skipped:
        raise SystemExit(1)
