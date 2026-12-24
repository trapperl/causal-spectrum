"""129. Verify board optima, tie rules, control policies and device parity."""
import unittest

import numpy as np

import menu129 as menu
import world129 as w


def _sample(batch):
    rng = np.random.default_rng(128949)
    shape = (batch, w.N, w.N, 2)
    return rng.random(shape) < .45, rng.random(shape, dtype=np.float32)


class Menu(unittest.TestCase):
    def test_every_line_against_exhaustive_oracle(self):
        known, prior = _sample(1)
        boards, bits, _ = menu.make_np(known, prior, 'smoke', 4)
        self.assertEqual(boards.shape, (1, 32, 24, 24))
        self.assertEqual(boards.dtype, np.bool_)
        self.assertEqual(bits.dtype, np.int64)
        np.testing.assert_array_equal(bits[0], [0]*16+[1]*16)
        noise = np.random.default_rng([w.SEEDS['smoke'], 4, 4]).integers(
            4096, size=(2, 12, w.N, w.N), dtype=np.int16).astype(int)
        q = np.round(4096*prior[0]).astype(int)
        v = (q*(4096-q)//1024)*(~known[0])
        catalogue = w.LINES.astype(int)
        for i, board in enumerate(boards[0]):
            b = i//16
            j = i % 16
            own, other = v[..., b], v[..., 1-b]
            if j < 4:
                score = (0, own, other, own+other)[j]
            else:
                score = own + noise[b, j-4]*menu.JITTER[j-4]//32
            score = (~known[0, ..., b])*((1 << 22)+score)
            # Catalogue order breaks ties by even parity, then by the
            # lexicographically first combination within each parity.
            ids = ((score.T if b else score) @ catalogue.T).argmax(1)
            np.testing.assert_array_equal(board.T if b else board, catalogue[ids])

    def test_controls(self):
        e = w.episode('smoke', 9, 8)
        measured = e.boards[:, :4].reshape(8, 2, 2, 24, 24).any(axis=2)
        prior = np.full(e.labels.shape, .5, np.float32)
        x, _, controls = menu.make_np(measured.transpose(0, 2, 3, 1), prior, 'smoke', 9)
        self.assertFalse((x.reshape(8, 2, 16, 24, 24) & measured[:, :, None]).any())
        np.testing.assert_array_equal(x.sum((2, 3)), 144)
        np.testing.assert_array_equal(controls['count'], 0)
        known, prior = _sample(13)
        boards, bits, choices = menu.make_np(known, prior, 'stress', 7)
        self.assertEqual(set(choices), {'variance', 'count', 'random'})
        for data in choices.values():
            self.assertEqual(data.shape, (len(known),))
            self.assertEqual(data.dtype, np.int64)
        np.testing.assert_array_equal(choices['random'],
            np.random.default_rng([w.SEEDS['stress'], 7, 5]).integers(32, size=len(known)))
        for i, (plans, cmds) in enumerate(zip(boards, bits, strict=True)):
            scores = []
            for x, b in zip(plans, cmds, strict=True):
                eligible = x & ~known[i, ..., b]
                q = np.rint(prior[i, ..., b][eligible]*4096).astype(int)
                scores.append((int(eligible.sum()), int((q*(4096-q)//1024).sum())))
            count = max(range(32), key=lambda j: scores[j][0])
            self.assertIn(count, (0, 16))
            self.assertEqual(choices['count'][i], count)
            self.assertEqual(choices['variance'][i], max(range(32), key=scores.__getitem__))
            # Each utility maximizes the same number of unknowns on its axis.
            for b in (0, 1):
                self.assertEqual(len({scores[b*16+j][0] for j in range(16)}), 1)

    def test_all_ties_and_blindness_to_known_probabilities(self):
        known, prior = _sample(4)
        known[0] = True
        known[1] = False
        prior[1] = .5
        boards, _, choices = menu.make_np(known, prior, 'smoke', 5)
        first = np.tile(w.LINES[0], (24, 1))
        for i in range(32):
            np.testing.assert_array_equal(boards[0, i], first if i < 16 else first.T)
        np.testing.assert_array_equal(choices['count'][:2], 0)
        np.testing.assert_array_equal(choices['variance'][:2], 0)
        prior[known] = 1-prior[known]
        again, _, new = menu.make_np(known, prior, 'smoke', 5)
        np.testing.assert_array_equal(boards, again)
        for key in choices:
            np.testing.assert_array_equal(choices[key], new[key])

    def test_validation(self):
        known, prior = _sample(3)
        for k, p in ((known, prior[:2]), (known[:0], prior[:0]), (known.astype(int), prior),
                     (known, prior.astype(float)), (known, prior+2), (known, prior+np.nan)):
            with self.assertRaises(ValueError):
                menu.make_np(k, p, 'smoke', 6)

    @unittest.skipIf(menu.torch is None, 'Requires PyTorch')
    def test_tensor_and_numpy_agree(self):
        self.assertEqual(menu.parity('cpu'), dict(worlds=8, boards=256, exact=True))
