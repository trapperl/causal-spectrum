"""Run the offline hidden-defender lab with its real controls and a small DOM."""
import json
from pathlib import Path
import re
import shutil
import subprocess
import unittest
from unittest.mock import patch

import opponent_view as view


class OpponentView(unittest.TestCase):
    def render(self, snapshot):
        with patch.object(Path, 'write_text') as out:
            view.build(snapshot, 'test.html')
        return out.call_args.args[0]

    def test_bundle(self):
        with self.assertRaises(ValueError):
            self.render({'format': 'rook-v1'})
        initial = json.loads(view.DEFAULT.read_text())
        html = self.render(dict(initial, note='</script>'))
        self.assertEqual(html.count('</script>'), 1)
        self.assertNotIn('/* DATA */', html)
        self.assertNotIn('<script src=', html)
        self.assertNotIn('/* opponent_engine */', html)

    @unittest.skipUnless(shutil.which('node'), 'Node required for scripted controls')
    def test_live_controls(self):
        html = self.render(json.loads(view.DEFAULT.read_text()))
        page, script = html.split('<script>')
        ids = re.findall(r'\bid="([^"]+)"', page)
        self.assertEqual(len(ids), len(set(ids)))
        mock = """
        const assert=require('node:assert/strict');
        class El {
          setAttribute(k,v){this[k]=v}
          click(){this.clicked=true}
        }
        let tick=null, link, saved;
        function setInterval(fn){assert.equal(tick,null);tick=fn;return 1}
        function clearInterval(){tick=null}
        function setTimeout(fn){fn()}
        const nodes=Object.fromEntries(IDS.map(id=>[id,new El()]));
        const document={getElementById(id){assert.ok(nodes[id],id);return nodes[id]},
                        createElement(){return link=new El()}};
        const URL={createObjectURL(blob){saved=blob;return 'snapshot'},revokeObjectURL(){}};
        const Blob=class {constructor(parts){this.text=async()=>parts.join('')}};
        """
        checks = r"""
        (async()=>{
          assert.deepEqual(lab.snapshot(),initial);
          assert.equal(recent.length,0);
          assert.match($('board').innerHTML,/<use href="#rook"/);
          const original=$('scores').innerHTML;
          $('B').onclick();
          assert.deepEqual(lab.snapshot(),initial);
          $('batch').onclick();
          assert.equal(report.games,32);
          assert.equal(recent[0].name,'B');
          assert.equal(run.start,0);
          assert.ok(run.first.end>0);
          assert.equal(run.first.games,run.first.game.number);
          assert.equal(run.first.games,4);
          assert.equal(run.first.replies,47);
          assert.match($('scores').innerHTML,/<td>A<\/td><td>158<\/td><td>148<\/td>/);
          const replies=recent.filter(g=>g.number<=run.first.games)
                              .reduce((n,g)=>n+g.trace.length,0);
          assert.equal(run.first.replies,replies);
          assert.notEqual($('scores').innerHTML,original);
          // No confirmation on a reserved start or provisional decision.
          $('history').value='31';$('history').onchange();
          assert.equal(selected.outcome,'reserved');
          assert.deepEqual(selected.doubts,[0]);
          $('history').value='30';$('history').onchange();
          assert.deepEqual(selected.doubts,[3]);
          assert.equal(selected.after,0);
          assert.match($('decision').textContent,/Waiting/);
          assert.equal($('switch').hidden,false);
          $('switch').onclick();
          assert.equal(selected,run.first.game);
          assert.equal(ply,0);
          while(tick)tick();
          assert.equal(ply,selected.moves.length);
          $('first').onclick();
          $('next').onclick();
          assert.equal(ply,1);
          $('prev').onclick();
          assert.equal(ply,0);
          for(const row of selected.trace){
            $('progress').value=String(row.ply);
            $('progress').oninput();
            assert.equal(ply,row.ply);
            assert.match($('reply').textContent,new RegExp('^'+ply/2+' '));
          }
          $('last').onclick();
          assert.match($('decision').textContent,/Memory 2/);
          assert.equal($('example').hidden,false);
          assert.match($('example').textContent,/Black chose [a-h][1-8] over [a-h][1-8]/);
          for(const e of selected.examples){
            assert.equal(selected.moves[e.ply-1].slice(-2), e.played);
            assert.notEqual(e.played,e.other);
            assert.ok(e.opposite+1>=4*(e.support+1));
          }
          $('first').onclick();
          assert.equal($('example').hidden,true);
          $('last').onclick();
          assert.match($('profiles').innerHTML,/9\/9/);
          const learned=lab.snapshot();
          $('test').onclick();
          assert.deepEqual(lab.snapshot(),learned);
          $('save').onclick();
          assert.ok(link.clicked);
          assert.deepEqual(JSON.parse(await saved.text()),learned);
          $('C').onclick();$('auto').onclick();
          assert.equal(report.games,64);
          assert.equal(run.first.games,6);
          assert.equal(run.first.replies,60);
          assert.match($('scores').innerHTML,/<td>A<\/td><td>158<\/td><td>133<\/td>/);
          $('A').onclick();tick();
          assert.equal(report.games,96);
          assert.equal(run.name,'A');
          assert.equal(run.first.games,3);
          assert.equal(run.first.replies,36);
          assert.equal(report.active,0);
          assert.deepEqual(lab.test(starts).wins.A,baseline.wins.A);
          $('auto').onclick();
          assert.equal(tick,null);
          $('history').value='1';$('history').onchange();
          assert.equal(selected.number,95);
          $('restart').onclick();
          assert.deepEqual(lab.snapshot(),initial);
          assert.equal($('scores').innerHTML,original);
          $('load').onclick();assert.ok($('file').clicked);
          $('file').files=[saved];await $('file').onchange();
          assert.deepEqual(lab.snapshot(),learned);
          assert.equal(session.games,0);
          $('file').files=[{text:async()=>'{}'}];await $('file').onchange();
          assert.match($('notice').textContent,/Could not load/);
          assert.deepEqual(lab.snapshot(),learned);
          $('A').onclick();$('one').onclick();
          assert.equal(report.games,33);
          while(tick)tick();
          assert.deepEqual(lab.snapshot().profiles[0],initial.profiles[0]);
        })().catch(e=>{console.error(e);process.exitCode=1});
        """
        program = mock.replace('IDS', json.dumps(ids))+script.split('</script>')[0]+checks
        result = subprocess.run(['node'], input=program, text=True,
                                capture_output=True, timeout=60)
        self.assertEqual(result.returncode, 0, result.stderr)


if __name__ == '__main__':
    unittest.main()
