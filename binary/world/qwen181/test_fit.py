"""Direct SVD oracle and support checks for the paired Gram solver."""
from importlib.util import find_spec
import json
import unittest
from unittest.mock import patch

import numpy as np

from .fit import Unsupported, fit_pair
from .shared import factors, response_table


def _fixtures():
    rng = np.random.default_rng(181)
    for n, outputs, width in ((8, 11, 7), (16, 8, 11)):
        x = rng.integers(-8, 9, (n, width))
        w = rng.integers(-4, 5, (outputs, width))
        yield x, w


def _oracle(x, w, maps, stats):
    if set(maps) != {"walk", "svd"}:
        raise AssertionError("missing paired factorization")
    json.dumps(stats, allow_nan=False)
    for arm, (left, right) in maps.items():
        shared = arm == "walk"
        l, r, tail = factors(x, w, 3, shared=shared)
        b, _, _ = response_table(x, w, shared=shared)
        s = np.linalg.svd(b, compute_uv=False)
        row = stats[arm]
        if (left.shape != l.shape or right.shape != r.shape or not row["supported"] or
                left.dtype != np.float32 or right.dtype != np.float32):
            raise AssertionError("wrong shape, precision or support")
        # Singular vectors can change signs. Compare their composed map.
        np.testing.assert_allclose(left @ right, l @ r, rtol=0, atol=2e-5)
        np.testing.assert_allclose([row["sigma_max"], row["sigma_next"], row["ratio"],
                                    row["tail"], row["relative_tail"]],
                                   [s[0], s[3], s[3]/s[0], tail, tail/np.linalg.norm(s)],
                                   rtol=1e-9, atol=1e-11)


class FitTests(unittest.TestCase):
    def test_matches_direct_svd_without_large_gram(self):
        for x, w in _fixtures():
            original = x.copy(), w.copy()
            with patch.object(np.linalg, "eigh", wraps=np.linalg.eigh) as solve:
                maps, stats = fit_pair(x, w, 3)
            side = min(len(x), len(w))
            self.assertEqual([call.args[0].shape for call in solve.call_args_list],
                             [(side, side)]*2)
            _oracle(x, w, maps, stats)
            for source, copy in zip((x, w), original):
                np.testing.assert_array_equal(source, copy)

    def test_strict_support_for_both_arms(self):
        # A diagonal table has a flat normalized spectrum, but its raw
        # second singular value can land exactly on the support threshold.
        for peak in (10000, 10001):
            with self.assertRaises(Unsupported) as err:
                fit_pair(np.eye(2), np.diag([peak, 1]), 1)
            stats = err.exception.stats
            self.assertTrue(stats["walk"]["supported"])
            self.assertFalse(stats["svd"]["supported"])
            json.dumps(stats, allow_nan=False)
        maps, _ = fit_pair(np.eye(2), np.diag([9999, 1]), 1)
        self.assertEqual(len(maps), 2)

    def test_too_few_independent_responses_or_empty_masses(self):
        with self.assertRaises(Unsupported) as err:
            fit_pair(np.ones((24, 3)), np.eye(3), 1)
        for name in ("walk", "svd"):
            self.assertFalse(err.exception.stats[name]["supported"])
        with self.assertRaises(Unsupported) as err:
            fit_pair(np.eye(4), np.diag([0., 2., 1., 0.]), 1)
        self.assertEqual(err.exception.stats, dict(empty_rows=2, empty_columns=2))

    def test_invalid_or_interrupted(self):
        x = w = np.eye(3)
        for rank in (True, 0, -1, 3, 1.5):
            with self.assertRaises(ValueError):
                fit_pair(x, w, rank)
        with self.assertRaises(ValueError):
            fit_pair(x, w[:, :-1], 1)
        with self.assertRaises(FloatingPointError):
            fit_pair(x*np.nan, w, 1)

        def stop():
            raise TimeoutError

        with self.assertRaises(TimeoutError):
            fit_pair(x, w, 1, check=stop)


def parity(device="cpu"):
    """Verify both production branches on BF16 inputs with autocast enabled."""
    import torch
    for x, w in _fixtures():
        tx, tw = [torch.as_tensor(a, dtype=torch.bfloat16, device=device) for a in (x, w)]
        with torch.autocast(tx.device.type, dtype=torch.bfloat16):
            maps, stats = fit_pair(tx, tw, 3)
        arrays = {name: (l.cpu().numpy(), r.cpu().numpy()) for name, (l, r) in maps.items()}
        _oracle(x, w, arrays, stats)
        np.testing.assert_array_equal(tx.float().cpu().numpy(), x)
        np.testing.assert_array_equal(tw.float().cpu().numpy(), w)

    # A BF16 multiplication would collapse both rows to [1, 1] here.
    v = torch.tensor([[1., 0.], [1., 2.**-9]], device=device, dtype=torch.bfloat16)
    maps, stats = fit_pair(v, v.new_tensor([[1., 0.], [1., 1.]]), 1)
    if not all(stats[name]["supported"] for name in ("walk", "svd")):
        raise AssertionError("discovery response lost the small singular direction")


@unittest.skipUnless(find_spec("torch"), "requires installed PyTorch")
class TorchFitTests(unittest.TestCase):
    def test_torch_parity(self):
        parity()
