"""Independent pixel accounting checks for the integer drawing repair."""
import itertools
from pathlib import Path
import tempfile
import unittest
import xml.etree.ElementTree as ET

if __package__:
    from .ink_metrics import copy_stats, gallery, tally
else:
    from ink_metrics import copy_stats, gallery, tally


class MetricsTests(unittest.TestCase):
    def test_hidden_only_and_abstentions(self):
        # Visible bit 6 is ink but uncommitted. The six hidden states are
        # true ink, false ink, false white, true white and two abstentions.
        result = tally(0b1010101, 0b0111111, 0b1000011, 0b0001111)
        self.assertEqual(result, dict(
            tp=1, fp=1, fn=2, tn=1, unresolved=2, hidden_ink=3,
            committed_ink=2, stalled=0, wrong_white=1, unresolved_ink=1,
            pages=1, hidden=6, committed=4))
        self.assertTrue(all(type(v) is int for v in result.values()))

    def test_pixel_conservation(self):
        for truth, hidden, ink, committed in itertools.product(range(8), repeat=4):
            if ink & hidden & ~committed:
                with self.assertRaises(ValueError):
                    tally(truth, hidden, ink, committed)
                continue
            r = tally(truth, hidden, ink, committed)
            self.assertEqual(r['tp'] + r['fn'], r['hidden_ink'])
            self.assertEqual(r['tp'] + r['fp'], r['committed_ink'])
            self.assertEqual(r['wrong_white'] + r['unresolved_ink'], r['fn'])
            self.assertEqual(r['tp'] + r['fp'] + r['wrong_white'] + r['tn'],
                             r['committed'])
            self.assertEqual(r['committed'] + r['unresolved'], r['hidden'])

    def test_blank_margins_do_not_recover_ink(self):
        for committed in (0, 7):
            r = tally(1, 7, 0, committed)
            self.assertEqual((r['stalled'], r['tp'], r['fn']), (1, 0, 1))
            self.assertEqual(tally(0, 7, 0, committed)['stalled'], 0)

    def test_copy_stats(self):
        # Best overlap of 011 and 101 is one pixel out of three.
        r = copy_stats([0, 3, 5, 5, 32], [0, 5, 5, 8])
        self.assertEqual(r, dict(drafts=5, exact=3, unique=4, empty=1,
                                 best_jaccard_bp_sum=33333))
        self.assertTrue(all(type(v) is int for v in r.values()))
        with self.assertRaises(ValueError):
            copy_stats([5], [])

    def test_invalid_pages(self):
        for bad in (True, -1, 1 << 784, "1"):
            with self.assertRaises(ValueError):
                copy_stats([bad], [1])
            with self.assertRaises(ValueError):
                tally(0, 1, 0, bad)

    def test_gallery_pixel_locations_and_order(self):
        with tempfile.TemporaryDirectory(dir=".") as tmp:
            path = Path(tmp, "gallery.svg")
            gallery(path, [("A & <B>", [0, 1, 1 << 28, 1 << 783] + [1] * 7)])
            root = ET.parse(path).getroot()
            self.assertEqual(root.findall("{*}text")[-1].text, "A & <B>")
            pages = root.findall("{*}g")
            self.assertEqual(len(pages), 11)
            self.assertEqual([p.find("{*}path").get("d") for p in pages[:4]],
                             ["", "M0 0h1v1h-1Z", "M0 1h1v1h-1Z", "M27 27h1v1h-1Z"])
            self.assertNotEqual(pages[0].get("transform"), pages[10].get("transform"))

    def test_gallery_distinguishes_failed_and_empty(self):
        label = "butterfly no_roles"
        with tempfile.TemporaryDirectory(dir=".") as tmp:
            path = Path(tmp, "gallery.svg")
            gallery(path, [(label, [None, 0, 1, None])])
            root = ET.parse(path).getroot()
            self.assertEqual(root.findall("{*}text")[-1].text, label)
            pages = root.findall("{*}g")
            self.assertEqual(len(pages), 4)
            left = int(pages[0].get("transform").split("(")[1].split()[0])
            self.assertGreater(left - 24, len(label) * 11)
            for i in (0, 3):
                self.assertEqual(pages[i].find("{*}text").text, "FAILED")
                self.assertIsNone(pages[i].find("{*}path"))
            self.assertEqual(pages[1].find("{*}path").get("d"), "")
            self.assertTrue(pages[2].find("{*}path").get("d"))


if __name__ == "__main__":
    unittest.main()
