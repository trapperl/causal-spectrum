"""Offline CPU checks of the read-only source path and 182 scan."""
from pathlib import Path
import unittest

from . import guard


if __name__ == "__main__":
    guard._cpu_only()
    guard.versions()
    here = Path(__file__).resolve().parent
    suite = unittest.TestSuite()
    for number in range(177, 183):
        tests = unittest.TestLoader().discover(str(here.parent / f"qwen{number}"),
                                               top_level_dir=str(here.parents[2]))
        if not tests.countTestCases():
            raise SystemExit("missing CPU tests")
        suite.addTests(tests)
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    if not result.wasSuccessful() or result.skipped:
        raise SystemExit(1)
