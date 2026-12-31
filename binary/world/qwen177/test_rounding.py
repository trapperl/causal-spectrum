"""CPU checks for 177's packed comparison."""

import importlib.util
import unittest
from unittest.mock import patch

import numpy as np

from binary.world.qwen177 import rounding as codec


class RoundingTest(unittest.TestCase):
    def test_layout(self):
        # Check every bit position against a separate integer implementation.
        x = np.random.default_rng(177).integers(8, size=(7, 128), dtype=np.uint8)
        encoded = np.empty((7, 48), dtype=np.uint8)
        codec._encode(x, encoded)
        for row, packed in zip(x, encoded):
            for i in range(16):
                word = sum(int(v) << (3 * j) for j, v in enumerate(row[i::16]))
                self.assertEqual(packed[i::16].tobytes(), word.to_bytes(3, "little"))
        y = np.empty_like(x)
        codec._decode(encoded, y)
        np.testing.assert_array_equal(x, y)

    @unittest.skipUnless(importlib.util.find_spec("torch"), "requires torch")
    def test_tiled_round_trip(self):
        import torch

        x = torch.randn(5, 256, generator=torch.Generator().manual_seed(177))
        x[0, :128] = 0
        x[0, 128:] *= 20
        x = x.bfloat16()
        original = x.clone()
        with patch.object(codec, "_TILE", 512):
            data, scales = codec.pack(x)
            size = data.numel() + scales.numel() * scales.element_size()
            self.assertEqual(size * 8, x.numel() * 3.125)
            actual = codec.unpack((data, scales))
        self.assertTrue(torch.equal(x, original))
        self.assertEqual(actual.dtype, torch.bfloat16)
        groups = x.float().view(-1, 128)
        scale = (groups.abs().amax(1, keepdim=True) / 3).bfloat16().float()
        scale[scale == 0] = 1
        levels = (groups / scale).round().clamp(-3, 3)
        expected = (levels * scale).bfloat16().view_as(x)
        self.assertTrue(torch.equal(actual, expected))
        with self.assertRaises(ValueError):
            codec.pack(x[:, :-1])
        with self.assertRaises(ValueError):
            codec.unpack((data, scales[:-1]))
        x[0, 0] = float("nan")
        with self.assertRaises(ValueError):
            codec.pack(x)


if __name__ == "__main__":
    unittest.main()
