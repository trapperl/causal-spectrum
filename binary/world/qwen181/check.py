"""Offline CPU suite at the reviewed 181 pin."""
from pathlib import Path
import unittest

from .guard import versions


if __name__ == "__main__":
    versions()
    here = Path(__file__).resolve().parent
    suite = unittest.TestSuite()
    for number in range(177, 182):
        tests = unittest.TestLoader().discover(str(here.parent / f"qwen{number}"),
                                               top_level_dir=str(here.parents[2]))
        if not tests.countTestCases():
            raise SystemExit("missing CPU tests")
        suite.addTests(tests)
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    if not result.wasSuccessful() or result.skipped:
        raise SystemExit(1)
