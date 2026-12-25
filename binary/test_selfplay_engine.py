"""Browser and Python self-play must learn, freeze, save and resume identically."""
import json
from pathlib import Path
import shutil
import subprocess
import unittest

import practice_chess as game
import rook_selfplay as selfplay


@unittest.skipUnless(shutil.which('node'), 'Self-play engine checks require Node')
class SelfPlayEngine(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.engine = Path(__file__).with_name('practice_engine.js').read_text(encoding='utf-8')
        cls.tests = list(game.evaluation_set())

    def js(self, script, **extra):
        # No precomputed moves or scores. Only held-out starting boards,
        # and a Python memory when testing import or incremental training.
        data = dict(starts=len(self.tests), tests=self.tests, limit=game.LIMIT, start=self.tests[0])
        head = "const {data,extra} = JSON.parse(require('fs').readFileSync(0,'utf8'));"
        run = subprocess.run(['node', '-e', self.engine+head+script],
                             input=json.dumps(dict(data=data, extra=extra)),
                             text=True, capture_output=True, timeout=60)
        self.assertEqual(run.returncode, 0, run.stderr)
        return json.loads(run.stdout)

    def test_two_learners_match_on_every_checkpoint(self):
        result = self.js("""
            const pair=createSelfPlay(data);
            let last=0;
            const reports=extra.points.map(n=>{
                pair.train(n-last);
                last=n;
                return pair.report();
            });
            console.log(JSON.stringify({reports,saved:pair.snapshot()}));
        """, points=game.STAGES)
        player = selfplay.Player()
        for n, actual in zip(game.STAGES, result['reports'], strict=True):
            player.train(n-player.games)
            self.assertEqual(actual, player.report(), n)
        self.assertEqual(result['saved'], player.snapshot())
        self.assertTrue(all(k%71 for k in player.black))

    def test_all_pairings_and_read_only_replays(self):
        player = selfplay.Player()
        player.train(128)
        saved = player.snapshot()
        result = self.js("""
            const pair=createSelfPlay(data,extra.saved);
            const matches=data.tests.map(s=>[pair.play(s,false,false),pair.play(s,true,false),
                                              pair.play(s,false,true),pair.play(s)]);
            pair.report();
            console.log(JSON.stringify({matches,saved:pair.snapshot()}));
        """, saved=saved)
        self.assertEqual(result['saved'], saved)
        for start, actual in zip(self.tests, result['matches'], strict=True):
            self.assertEqual(actual, [player.play(start, w, b)
                                      for w,b in [(False,False),(True,False),(False,True),(True,True)]])

    def test_resume_with_detached_memories_and_wrong_mode(self):
        player = selfplay.Player()
        player.train(77)
        actual = self.js("""
            const assert=require('node:assert/strict');
            const pair=createSelfPlay(data,extra.saved);
            const prior=pair.snapshot();
            prior.black[0][1][0]+=999;
            extra.saved.black[1][1][1]+=999;
            assert.equal(pair.train(3),80);
            assert.throws(()=>pair.train(-1));
            assert.throws(()=>createPractice(data,pair.snapshot()));
            assert.throws(()=>createSelfPlay(data,createPractice(data).snapshot()));
            const next=createSelfPlay(data,JSON.parse(JSON.stringify(pair.snapshot())));
            next.train(66);
            console.log(JSON.stringify(next.snapshot()));
        """, saved=player.snapshot())
        player.train(69)
        self.assertEqual(actual, player.snapshot())


if __name__ == '__main__':
    unittest.main()
