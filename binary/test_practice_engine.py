"""Check live browser practice independently of the saved result display."""
import json
from pathlib import Path
import shutil
import subprocess
import unittest

import practice_chess as game


@unittest.skipUnless(shutil.which('node'), 'Browser engine checks require Node')
class LivePractice(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        here = Path(__file__).resolve().parent
        results = here.parent/'results/spectrum/practice'
        cls.engine = (here/'practice_engine.js').read_text(encoding='utf-8')
        cls.record = json.loads((results/'replay.json').read_text())
        cls.saved = json.loads((results/'player.json').read_text())
        cls.tests = list(game.evaluation_set())

    def js(self, script, **extra):
        # Never send recorded scores or moves to the browser during training.
        data = dict(starts=len(self.tests), tests=self.tests, limit=game.LIMIT,
                    start=self.record['start'])
        head = "const {data,extra} = JSON.parse(require('fs').readFileSync(0,'utf8'));"
        proc = subprocess.run(['node', '-e', self.engine+head+script],
                              input=json.dumps(dict(data=data, extra=extra)),
                              text=True, capture_output=True, timeout=60)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        return json.loads(proc.stdout)

    def test_train_from_empty_reproduces_both_opponents(self):
        result = self.js("""
            const engine = createPractice(data);
            let last=0;
            const rows=extra.points.map(n=>{
                engine.train(n-last);
                engine.train(n-last,true);
                last=n;
                return engine.report();
            });
            console.log(JSON.stringify({rows, memory:engine.snapshot()}));
        """, points=game.STAGES)
        self.assertEqual(result['memory'], self.saved)
        for row, stage in zip(result['rows'], self.record['stages'], strict=True):
            self.assertEqual(row['games'], row['other_games'])
            self.assertEqual(row['wins'], row['retained_wins'])
            # The Python report's retained_wins always replays fully trained A.
            for k, expected in stage.items():
                if k != 'retained_wins':
                    self.assertEqual(row[k], expected, (row['games'], k))

    def test_python_checkpoint_replays_match_and_leave_memory_intact(self):
        result = self.js("""
            const engine = createPractice(data,extra.saved);
            const replay = data.tests.map(s=>[engine.play(s),engine.play(s,true),
                                             engine.play(s,true,true)]);
            engine.report();
            console.log(JSON.stringify({replay, memory:engine.snapshot()}));
        """, saved=self.saved)
        self.assertEqual(result['memory'], self.saved)
        a, b = dict(self.saved['costs']), dict(self.saved['other_costs'])
        for start, games in zip(self.tests, result['replay'], strict=True):
            for replay, (memory, other) in zip(games, [(a, False), (b, True), (a, True)], strict=True):
                outcome, _, moves = game.play(start, memory, alternative=other)
                self.assertEqual(replay, dict(outcome=outcome, moves=moves))

    def test_independent_batch_sizes_resume_and_restart(self):
        out = self.js("""
            const first = createPractice(data);
            first.train(11,true);
            first.train(300);
            const second = createPractice(data,first.snapshot());
            second.train(212);
            second.train(501,true);
            const reset = createPractice(data);
            console.log(JSON.stringify([second.snapshot(),reset.snapshot()]));
        """)
        self.assertEqual(out[0], self.saved)
        self.assertEqual(out[1], dict(format='rook-v1', games=0, costs=[], discarded=0,
                                      other_games=0, other_costs=[], other_discarded=0))


if __name__ == '__main__':
    unittest.main()
