"""Exact Python/browser parity for hidden switches, consolidation and recall."""
import json
from pathlib import Path
import shutil
import subprocess
import unittest

import opponent_game as game
import opponent_model as model
import practice_chess as chess


@unittest.skipUnless(shutil.which('node'), 'Opponent engine checks require Node')
class OpponentEngine(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.engine = '\n'.join(Path(__file__).with_name(name).read_text(encoding='utf-8')
                               for name in ['practice_engine.js', 'opponent_engine.js'])
        cls.initial = game.warm().dumps()

    def js(self, script, **data):
        head = """
            const {start,extra}=JSON.parse(require('fs').readFileSync(0,'utf8'));
            const assert=require('node:assert/strict');
            let lab=createOpponentLab(start);
        """
        result = subprocess.run(['node', '-e', self.engine+head+script],
                                input=json.dumps(dict(start=json.loads(self.initial), extra=data)),
                                text=True, capture_output=True, timeout=60)
        self.assertEqual(result.returncode, 0, result.stderr)
        return json.loads(result.stdout)

    def test_every_move_and_inference_across_switches(self):
        names = 'A'*16+'B'*32+'A'*16+'C'*32+'B'*16+'A'*16
        result = self.js("""
            let resumed=0;
            const games=Array.from(extra.names,name=>{
                const game=lab.play(name), carried=lab.report().doubts;
                if (carried.some(Boolean)) {
                    const saved=JSON.stringify(lab.snapshot());
                    lab=createOpponentLab(JSON.parse(saved));
                    assert.deepEqual(lab.report().doubts,carried);
                    resumed++;
                }
                return {...game,carried};
            });
            assert.ok(resumed>0);
            const prior=lab.snapshot(), scores=lab.test(extra.starts);
            assert.deepEqual(lab.snapshot(),prior);
            console.log(JSON.stringify({games,scores,saved:prior,report:lab.report()}));
        """, names=names, starts=list(chess.evaluation_set()))
        player = model.Player.loads(self.initial)
        for n, (name, actual) in enumerate(zip(names, result['games'], strict=True)):
            slots = len(player.profiles)
            scores = player.doubts.copy()
            expected = game.practice(player, name, trace=True)
            if expected['outcome'] != 'reserved' and expected['informative']:
                for i, strikes in enumerate(expected['strikes']):
                    change = -2 if strikes == 0 else 1 if strikes == 1 else 3
                    scores[i] = min(model.CONFIRM, max(0, scores[i]+change))
            self.assertEqual(actual['doubts'], scores, n)
            self.assertEqual(actual['carried'], player.doubts, n)
            self.assertEqual(actual['confirmed'],
                             expected['outcome'] != 'reserved' and not any(player.doubts), n)
            for field in ['start', 'moves', 'outcome', 'before', 'choice', 'pause']:
                self.assertEqual(actual[field], expected[field], (n, field))
            self.assertEqual(actual['after'], expected['active'], n)
            self.assertEqual(actual['created'], len(player.profiles) > slots, n)
            trace = [dict(ply=2*i, conflicts=strikes, choice=c,
                          active=c if c is not None and c < slots else -1)
                     for i, (strikes, c) in enumerate(expected['trace'], 1)]
            self.assertEqual(actual['trace'], trace, n)
            used = [expected['before']] + [row['active'] for row in trace]
            self.assertEqual(actual['used'], used[:(len(actual['moves'])+1)//2], n)
        self.assertEqual(json.dumps(result['saved'], separators=(',', ':')).encode(),
                         player.dumps())
        self.assertEqual(result['report'], dict(games=len(names), active=player.active,
                         doubts=player.doubts,
                         profiles=[dict(games=p.games, positions=len(p.costs))
                                   for p in player.profiles], bytes=len(player.dumps())))
        for name in 'ABC':
            wins = [i for i, start in enumerate(chess.evaluation_set())
                    if game.play(start, name, player)['outcome'] == 'mate']
            self.assertEqual(result['scores']['wins'][name], wins)
            self.assertEqual(result['scores'][name], len(wins))

    def test_new_profile_freezes_and_original_is_unchanged(self):
        result = self.js("""
            for (let i=0;i<720;i++) lab.play("B");
            const saved=lab.snapshot();
            assert.deepEqual(saved.profiles[0],start.profiles[0]);
            console.log(JSON.stringify(saved));
        """)
        player = model.Player.loads(self.initial)
        for _ in range(720):
            game.practice(player, 'B')
        self.assertEqual(player.profiles[1].games, model.FREEZE)
        self.assertEqual(result, json.loads(player.dumps()))

    def test_detached_snapshots_and_invalid_input(self):
        result = self.js("""
            const p=start.profiles[0], saved=lab.snapshot();
            const reject=delta=>assert.throws(()=>createOpponentLab({...start,...delta}));
            reject({format:'rook-self-v1'});
            reject({profiles:[]});
            reject({profiles:Array(9).fill(p)});
            reject({active:1});
            reject({games:4000000001});
            for (const doubts of [undefined,null,{},[],[1,2],[-1],[10],[1.5],[true],['2']]) {
                reject({doubts});
            }
            for (const delta of [{games:513},{counts:[0]},{counts:Array(81).fill(-1)},
                {counts:Array(81).fill(9999)},{costs:[[0,14]]},{costs:[[262144,0]]},
                {costs:[[0,0],[0,0]]},{costs:[[1,true]]}]) {
                reject({profiles:[{...p,...delta}]});
            }
            assert.throws(()=>lab.play('D'));
            assert.throws(()=>createOpponentLab({...start,games:4000000000}).play('A'));
            start.doubts[0]++;
            saved.doubts[0]++;
            lab.report().doubts[0]++;
            p.counts[0]++;
            p.costs[0][1]++;
            saved.profiles[0].counts[0]++;
            saved.profiles[0].costs[0][1]++;
            console.log(JSON.stringify(lab.snapshot()));
        """)
        self.assertEqual(result, json.loads(self.initial))


if __name__ == '__main__':
    unittest.main()
