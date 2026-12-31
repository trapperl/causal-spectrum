"""Mandatory offline preflight of both the original decoder and new folds."""
from pathlib import Path
import unittest

from .guard import versions


if __name__ == "__main__":
    versions()
    folder = Path(__file__).resolve().parent
    packages = [folder.parent / "qwen177", folder]
    suite = unittest.TestSuite(unittest.TestLoader().discover(
        str(p), top_level_dir=str(folder.parents[2])) for p in packages)
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    if not result.wasSuccessful() or result.skipped or not result.testsRun:
        raise SystemExit(1)
