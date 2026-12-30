"""Local pipe and sealing fixtures. No study worlds."""
import os
from pathlib import Path
from types import SimpleNamespace
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import protocol
import run
import score
from test_score import summaries


def fixture(n, probe):
    # Tiny mechanical battery of switches. Only eight possible input frames.
    a, b, c = n & 1, (n >> 1) & 1, (n >> 2) & 1
    cue = bytes([a, 17, b, 17, 17, 17, c, 17, 17, 17])
    lamp = (a == b) if probe == 91 else ((a == b) and c)
    return SimpleNamespace(cue=cue, action=probe, channel=1, answer=19 if lamp else 71)


class Checks(unittest.TestCase):
    def test_allocation_invariants(self):
        # A root may reuse a slot. A fitted map needs separate table storage.
        w = protocol.Worker(None, 'full')
        train = [fixture(0, 12)] * 512
        def stats(roles, added):
            active = int(bool(roles))
            line = f'STATS 5000 1 1 0 {active} 0 1 0 {active} {roles} 0 {added} 0'
            with patch.object(w, 'send'), patch.object(w, 'receive', return_value=line):
                return w.stats(train)[0]
        self.assertEqual(stats(0, 0)['base_bytes'], 5000)
        self.assertEqual(stats(2, 3000)['base_bytes'], 2000)
        for bad in ((0,-1), (2,0), (2,5001)):
            with self.assertRaises(ValueError):
                stats(*bad)

    def test_trace_rejected(self):
        deps = {8: (0, 2, 3, 0), 9: (1, 1, 2, 1)}
        pack = lambda *h: protocol.PACK.pack(*h, *([65536]*256))
        ok = pack(2, 1, 3, 1)
        protocol.verify_trace(deps, 9, ok)
        for row in (pack(1,1,3,1), pack(2,0,3,1), pack(2,1,1,1), pack(2,1,3,0)):
            with self.assertRaises(ValueError):
                protocol.verify_trace(deps, 9, row)
        with self.assertRaises(ValueError):
            protocol.verify_trace(deps, 9, ok, 1)
        with self.assertRaises(ValueError):
            protocol.unpack(ok)

    def test_answer_boundary(self):
        t = fixture(0,91)
        digest = run.input_digest([], [t])
        changed = run.input_digest([t], [])
        t.answer += 1
        self.assertEqual(digest, run.input_digest([], [t]))
        self.assertNotEqual(changed, run.input_digest([t], []))
        for arm, i in [('no_text', 0), ('no_image', 2), ('no_sound', 6)]:
            q = fixture(7,91)
            self.assertEqual(bytes.fromhex(protocol.wire(q, 512, arm).split()[0])[i], 0)

    def test_sealing_and_report(self):
        # Fabricated ledger only. Reject a changed seal before any scoring.
        records = []
        for i in range(16):
            for arm in protocol.TRAINED:
                counters = {f'{key}_{j}': 1 for j in range(7)
                            for key in ('added','depth','fanout','witness')}
                counters.update(bytes=200 if arm=='unmerged' else 100)
                records.append(dict(arm=arm, stats=counters, fit_ns=10**6, peak_kib=1000,
                                    total_ns=10**7, predict_ns=1000))
        lock = run.encoded(dict(records=records, smoke=dict(projected_total_ms=1),
                                 environment=dict(commit='fixture', compiler='fixture',
                                                  python='fixture', machine='fixture')))
        with TemporaryDirectory(dir=os.environ.get('CS168_BIN', '.')) as temp:
            out = Path(temp)
            run.write(out/'locked.json', lock)
            with self.assertRaises(ValueError):
                run.summarize(out, run.sha(lock+b'!'))
            with patch.object(run, 'checked_rows', return_value=([],{},0)), \
                 patch.object(score, '_world', side_effect=summaries()):
                run.summarize(out, run.sha(lock))
            actual = run.get(out/'metrics.json')
            self.assertFalse(actual['gates']['walk'])
            self.assertTrue(actual['gates']['merge'])
            self.assertTrue((out/'report.md').is_file())


@unittest.skipUnless('CS168_BIN' in os.environ, 'requires built C++ fixtures')
class Pipes(unittest.TestCase):
    def setUp(self):
        self.out = Path(os.environ['CS168_BIN'])

    def test_batch_and_replay(self):
        train = [fixture(i, a) for a in (91, 12) for i in range(512)]
        probes = [fixture(i, 12) for i in range(8)]
        for arm in protocol.TRAINED:
            if arm=='stream':
                continue
            with self.subTest(arm=arm):
                results, meta = protocol.run_arm(self.out, arm, 42, train, probes)
                self.assertEqual(meta['stats']['blocks'], 2)
                if arm=='full':
                    for i,t in enumerate(probes):
                        row = protocol.PACK.unpack_from(results[arm], i*protocol.PACK.size)
                        self.assertEqual(row[:3], (2,1,69))
                        self.assertEqual(row[4+t.answer], max(row[4:]))
                    self.assertEqual(results['full'], results['cut2'])
                    self.assertEqual(results['cut1'], results['cut_both'])
                    self.assertNotEqual(results['full'], results['cut1'])
                if arm=='expire':
                    self.assertEqual(meta['stats']['learned'], 0)

    def test_stream_reset(self):
        t = fixture(1, 91)
        with protocol.worker(self.out, 'stream', 0) as w:
            w.send("T " + protocol.wire(t, protocol.GAP, 'stream'))
            self.assertEqual(w.receive(), 'READY')
            w.send(f"{t.answer}\n")
            self.assertEqual(w.stats([t])[0]['learned_bytes'], 525)
            before = w.predict(t, 0)
            w.predict(fixture(2, 12), 0)
            self.assertEqual(w.predict(t, 0), before)
            self.assertEqual(w.stats([t])[0]['learned_bytes'], 525)

    def test_seven_publications(self):
        # Mix fitted and root-only publications, then verify the entire ledger
        # and reverse replay through the real worker. No study generator.
        train = [fixture(i, a) for a in (91, 12) for i in range(512)]
        for action in range(20,25):
            fixed = fixture(0, action)
            train.extend([fixed]*512)
        probes = train[::512]
        for arm in protocol.TRAINED:
            if arm == 'stream':
                continue
            with self.subTest(arm=arm):
                _, meta = protocol.run_arm(self.out, arm, 42, train, probes)
                s = meta['stats']
                self.assertEqual(s['blocks'], 7)
                self.assertEqual(s['base_bytes']+sum(s[f'added_{i}'] for i in range(7)),
                                 s['bytes'])
                for i in range(2,7):
                    self.assertEqual(s[f'depth_{i}'], 0)


if __name__ == '__main__':
    unittest.main()
