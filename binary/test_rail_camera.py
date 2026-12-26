"""Camera invariants and blind integer decoding on a different arrangement."""
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

import numpy as np

from rail_camera import SIDE, render


def start():
    pieces = [4, 2, 3, 5, 6, 3, 2, 4]
    return np.array(pieces + [1]*8 + [0]*32 + [-1]*8 + [-v for v in pieces], dtype='i1')


class CameraTests(unittest.TestCase):
    def test_prefix_and_occlusion(self):
        boards = np.tile(start(), (70, 1))
        clear = render(boards, 711)
        self.assertEqual(clear.shape, (70, SIDE, SIDE))
        self.assertEqual(clear.dtype, np.uint8)
        self.assertFalse(np.array_equal(clear[0], clear[1]))
        self.assertFalse(np.array_equal(clear, render(boards, 712)))
        changed = np.arange(len(boards)) > 64
        boards[changed] = 0
        altered = render(boards, 711, obstruct=changed)
        np.testing.assert_array_equal(clear[:65], altered[:65])
        np.testing.assert_array_equal(clear[:33], render(boards[:33], 711))
        self.assertFalse(np.array_equal(clear[:33], render(boards[:33], 711, obstruct=True)))

    def test_orientation_and_no_wrap(self):
        boards = np.zeros((40, 64), dtype='i1')
        empty = render(boards, 1001)
        boards[:, 0] = 6
        difference = render(boards, 1001) != empty
        self.assertTrue(difference[:, -24:, :24].any(axis=(1, 2)).all())
        self.assertFalse(difference[:, :-26, :].any() or difference[:, :, 26:].any())

    @unittest.skipUnless(shutil.which('g++'), 'requires g++')
    def test_held_out_tiles(self):
        initial = start()
        mirrored = initial.reshape(8, 8)[:, ::-1].ravel()
        calibration = np.repeat(np.stack((initial, mirrored)), 256, axis=0)
        # Shuffle every tile independently of the camera. Decoding sees only pixels.
        rng = np.random.default_rng(42)
        boards = np.stack([rng.permutation(initial) for _ in range(48)])
        frames = render(boards, 731)
        inputs = (calibration.tobytes() + render(calibration, 417).tobytes() + frames.tobytes())
        source = r"""
#include "rail_camera.h"
#include <iostream>
#include <sstream>
int main() {
    lens::Camera trained, restored;
    lens::Frame frame;
    std::array<std::int8_t, 512*64> labels;
    std::cin.read(reinterpret_cast<char*>(labels.data()), labels.size());
    for (int i=0; i<512; ++i) {
        std::array<int,64> board;
        std::copy_n(labels.begin()+64*i, 64, board.begin());
        std::cin.read(reinterpret_cast<char*>(frame.data()), frame.size());
        trained.observe(frame, board);
    }
    trained.finish();
    std::stringstream checkpoint;
    trained.write(checkpoint);
    restored.read(checkpoint);
    while (std::cin.read(reinterpret_cast<char*>(frame.data()), frame.size())) {
        auto costs = restored.costs(frame);
        if (trained.costs(frame)!=costs) return 1;
        for (const auto& row : costs)
            std::cout.put(char(std::min_element(row.begin(),row.end())-row.begin()));
    }
}
"""
        with tempfile.TemporaryDirectory() as folder:
            exe = Path(folder)/'camera'
            subprocess.run(['g++', '-std=c++17', '-O2', '-I', Path(__file__).resolve().parent,
                            '-x', 'c++', '-', '-o', exe], text=True, input=source,
                           env=dict(os.environ, TMPDIR=folder), check=True)
            decoded = subprocess.check_output([exe], input=inputs)
        self.assertEqual(decoded, (boards+6).tobytes())


if __name__ == '__main__':
    unittest.main()
