"""Exercise the standalone live chess controls using a minimal DOM in Node."""
import json
from pathlib import Path
import shutil
import subprocess
import unittest
from unittest.mock import patch

import practice_view as view


class PracticeView(unittest.TestCase):
    def test_incompatible_limits(self):
        with self.assertRaises(ValueError):
            view.build({'stages': [{}], 'limit': 1, 'starts': 160}, 'unused.html')

    @unittest.skipUnless(shutil.which('node'), 'Node required for scripted controls')
    def test_live_and_recorded_modes(self):
        with patch.object(Path, 'write_text') as out:
            view.build(json.loads(view.DEFAULT.read_text()), 'test.html')
        content = out.call_args.args[0]
        mock = """
        const assert=require('node:assert/strict');
        class El {
          constructor(){this.style={};this.children=[]}
          append(...kids){this.children.push(...kids)}
          add(x){this.children.push(x)}
          setAttribute(k,v){this[k]=v}
        }
        const nodes={}, Option=class {};
        const document={getElementById:k=>nodes[k]??=new El(),createElement:()=>new El(),
                        addEventListener(){}};
        let tick, work;
        function setInterval(fn){tick=fn;return 1}
        function clearInterval(){tick=null}
        function setTimeout(fn){work=fn;return 1}
        function clearTimeout(){work=null}
        function proceed(){const fn=work;work=null;fn()}
        """
        test = """
        assert.equal(mode,'self');
        assert.equal(selfReport.games,0);
        assert.equal(selfReport.white_wins,88);
        assert.equal(selfReport.black_defenses,72);
        $('savedTab').onclick();$('selfTab').onclick();
        $('train').onclick();proceed();
        assert.equal(selfReport.games,32);
        assert.ok(selfReport.white_positions>0);
        assert.ok(selfReport.black_positions>0);
        const learned=selfPlayer.snapshot();
        for(const k of ['white_wins','black_defenses','joint_wins']){
          $('matchup').onchange({target:{value:k}});
          assert.equal($('bScore').textContent,selfReport[k]+' / 160');
          const n=tests.filter((_,i)=>success(afterTest(i))).length;
          assert.equal(n,selfReport[k]);
          $('position').onchange({target:{value:42}});
          assert.deepEqual(pair[1].moves,afterTest(42).moves);
          play();while(tick)tick();
        }
        assert.deepEqual(selfPlayer.snapshot(),learned);
        assert.throws(()=>checkSelfMemory({...learned,games:0}));
        assert.throws(()=>checkSelfMemory({...learned,black:[[1,[0,-1]]]}));
        assert.throws(()=>checkMemory(learned));
        $('reset').onclick();assert.equal(selfReport.games,0);
        resetSelf(checkSelfMemory(JSON.parse(JSON.stringify(learned))));
        assert.deepEqual(selfPlayer.snapshot(),learned);
        $('liveTab').onclick();
        assert.equal($('wins').textContent,'88 / 160');
        assert.equal($('position').children.length,160);
        $('auto').onclick();proceed();$('auto').onclick();
        assert.equal(statusReport.games,32);assert.equal(work,null);
        assert.equal($('wins').textContent,'112 / 160');
        $('find').onclick();
        assert.equal(turn,0);assert.equal($('aBoard').innerHTML,$('bBoard').innerHTML);
        while(tick)tick();
        assert.match($('bStatus').textContent,/Checkmate/);
        $('savedTab').onclick();
        assert.equal($('bScore').textContent,'158 / 160');
        for(const button of $('checkpoints').children){
          button.onclick();play();while(tick)tick();
          assert.equal(turn,duration);assert.match($('bBoard').innerHTML,/<use href="#king"/);
        }
        $('liveTab').onclick();
        assert.equal($('bScore').textContent,'112 / 160');
        const checkpoint=player.snapshot();
        assert.throws(()=>checkMemory({...checkpoint,games:-1}));
        assert.throws(()=>checkMemory({...checkpoint,costs:[[1,0],[1,4]]}));
        assert.throws(()=>checkMemory({...checkpoint,other_costs:[[5,7]]}));
        reset(checkMemory(JSON.parse(JSON.stringify(checkpoint))));
        assert.equal(statusReport.games,32);assert.equal(statusReport.wins,112);
        $('reset').onclick();
        assert.equal(statusReport.games,0);assert.equal(statusReport.positions,0);
        $('auto').onclick();while(work)proceed();
        assert.equal(statusReport.games,512);
        assert.equal(statusReport.wins,158);assert.equal(statusReport.other_wins,25);
        $('other').onclick();
        assert.equal($('bScore').textContent,'54 / 160');
        $('train').onclick();proceed();
        assert.equal(statusReport.other_games,32);assert.equal(statusReport.wins,158);
        assert.equal(statusReport.practiced_other_wins,stages.find(s=>s.games===32).practiced_other_wins);
        $('selfTab').onclick();assert.deepEqual(selfPlayer.snapshot(),learned);
        $('auto').onclick();proceed();$('auto').onclick();
        assert.equal(selfReport.games,64);assert.equal(work,null);
        $('liveTab').onclick();assert.equal(statusReport.games,512);
        assert.equal(statusReport.other_games,32);
        """
        script = content.split('<script>')[1].split('</script>')[0]
        subprocess.run(['node'], input=mock + script + test, text=True, check=True)


if __name__ == '__main__':
    unittest.main()
