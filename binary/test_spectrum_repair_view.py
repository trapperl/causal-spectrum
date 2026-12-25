"""Validate the offline repair replay, commands, synchronized controls and probes."""
import json
from pathlib import Path
import re
import shutil
import subprocess
import unittest
from unittest.mock import patch

import spectrum_repair_view as view


def _example():
    def stripe(n):
        return ''.join(str(int(i//24 % 4 == n)) for i in range(576))

    def check(n):
        wrong = ''.join(str(int(i == 24*n+2)) for i in range(576))
        return dict(command=1, board=stripe(n), conflicts=wrong)

    # Synthetic frames isolate rendering and validation from the planner.
    start, goal = stripe(0), stripe(1)
    actual = [start]*31+[goal]
    return dict(seed=23, start=start, goal=goal, commands='01'*16,
                before=[start]*2+[goal]*29+[start], after=actual.copy(), actual=actual,
                known=stripe(0), probes=[check(n) for n in range(1, 4)],
                initial_bytes=810, final_bytes=810, hidden='</script>')


def _render(record):
    with patch.object(Path, 'write_text') as out:
        view.build(record, 'example.html')
    return out.call_args.args[0]


class RepairView(unittest.TestCase):
    def test_static_bundle(self):
        html = _render(_example())
        self.assertEqual(html.count('</script>'), 1)
        self.assertNotIn('<script src=', html)
        self.assertNotIn('/* RECORD */', html)
        value = json.loads(html.split('const data=')[1].split(';')[0])
        example = _example()
        del example['hidden']
        self.assertEqual(value, example)

    def test_bad_records(self):
        for changes in [dict(seed=-1), dict(commands='</script>'), dict(after=[]),
                        dict(goal='1'*575), dict(probes=[]), dict(known='2'*576)]:
            with self.subTest(keys=list(changes)), self.assertRaises(ValueError):
                _render(dict(_example(), **changes))
        for changes in [dict(command=0), dict(board='0'*576), dict(conflicts='1'*576)]:
            row = _example()
            row['probes'][0].update(changes)
            with self.subTest(keys=list(changes)), self.assertRaises(ValueError):
                _render(row)

    @unittest.skipUnless(shutil.which('node'), 'Node required for scripted controls')
    def test_worked_example(self):
        path = Path(__file__).resolve().parents[1]/'results/spectrum/repair/example.json'
        self.run_view(json.loads(path.read_text()), """
        assert.equal($('beforeDiff').textContent,'28 cells wrong');
        assert.equal($('actualGoal').textContent,'Exact goal');
        assert.equal(sum(wrong),428);assert.equal(sum(fixed),0);
        assert.equal($('trace').children.length,32);
        $('jump').onclick();
        assert.equal(frame,5);
        assert.equal($('beforeDiff').textContent,'2 cells wrong');
        assert.match($('trace').children[4].className,/now/);
        $('next').onclick();
        assert.equal($('beforeDiff').textContent,'Matches simulator');
        for(const [index,total] of [0,1,1,6].entries()){
          $('steps').children[index].onclick();
          assert.equal($('sites').children.length,total);
          if(index===2)assert.match($('story').textContent,/144 sites still need/);
        }
        assert.match($('story').textContent,/All vertical directions/);
        """)

    def run_view(self, record, checks):
        page, script = _render(record).split('<script>')
        ids = re.findall(r'\bid="([^"]+)"', page)
        self.assertEqual(len(ids), len(set(ids)))
        mock = """
        const assert=require('node:assert/strict');
        class Element {
          constructor(){this.style={};this.children=[];this.props={};this.value='400'}
          setAttribute(k,v){this.props[k]=v}
          replaceChildren(...items){this.children=items}
          getContext(){return {clearRect(){},fillRect(){},strokeRect(){}}}
          focus(){this.focused=true}
        }
        const nodes=Object.fromEntries(IDS.map(id=>[id,new Element()]));
        let tick, key;
        const document={getElementById(id){assert.ok(nodes[id],id);return nodes[id]},
          createElement(){return new Element()},addEventListener(k,fn){key=fn}};
        function setInterval(fn){assert.ok(!tick);tick=fn;return 1}
        function clearInterval(){tick=null}
        """
        js = mock.replace('IDS', json.dumps(ids))+script.split('</script>')[0]+checks
        result = subprocess.run(['node'], input=js, text=True, capture_output=True, timeout=30)
        self.assertEqual(result.returncode, 0, result.stderr)

    @unittest.skipUnless(shutil.which('node'), 'Node required for scripted controls')
    def test_review(self):
        self.run_view(_example(), """
        assert.equal(frame,32);
        assert.equal($('beforeDiff').textContent,'288 cells wrong');
        assert.equal($('afterDiff').textContent,'Matches simulator');
        assert.equal($('actualGoal').textContent,'Exact goal');
        assert.match($('command').textContent,/Vertical/);
        $('jump').onclick();assert.equal(frame,3);
        $('prev').onclick();assert.equal($('beforeDiff').textContent,'Matches simulator');
        $('next').onclick();assert.equal(frame,3);
        key({key:'ArrowLeft',target:{tagName:'BODY'},preventDefault(){}});
        assert.equal(frame,2);
        $('first').onclick();assert.equal(frame,0);
        assert.equal($('prev').disabled,true);
        $('last').onclick();$('play').onclick();assert.equal(frame,0);
        tick();assert.equal(frame,1);$('play').onclick();assert.equal(tick,null);
        $('progress').value='31';$('progress').oninput();assert.equal(frame,31);
        $('play').onclick();$('speed').onchange();tick();
        assert.equal(frame,32);assert.equal(tick,null);
        assert.equal($('last').disabled,true);
        assert.equal($('counts').textContent,'576 / 576 measured · 3 conflicts');
        $('steps').children[0].onclick();
        assert.equal($('sites').children.length,0);
        assert.equal($('counts').textContent,'144 / 576 measured · 0 conflicts');
        $('steps').children[1].onclick();
        assert.equal($('sites').children.length,1);
        assert.match($('site').textContent,/Row 2, column 3.*check 1/);
        $('steps').children[2].onclick();
        assert.equal($('sites').children.length,2);
        assert.match($('site').textContent,/Row 3, column 3.*check 2/);
        $('sites').children[0].onclick();assert.ok($('sites').children[0].focused);
        assert.match($('site').textContent,/Row 2, column 3.*check 1/);
        assert.equal(frame,32);
        """)


if __name__ == '__main__':
    unittest.main()
