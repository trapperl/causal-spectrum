"""Check the offline bundle and exercise playback and column selection in Node."""
import json
from pathlib import Path
import re
import shutil
import subprocess
from unittest import TestCase, skipUnless
from unittest.mock import patch

import spectrum_share_view as view


def _fixture():
    # The distinctive six-bit blocks let a single check identify all shifts.
    def bit(peer, row):
        return f'{peer*4+row//6:06b}'[row % 6]

    def board(f):
        return ''.join(f(y, x) for y in range(24) for x in range(24))

    start = board(lambda y, x: str(int(x % 4 == 0)))
    goal = board(lambda y, x: str(int(x % 4 == 1)))
    rows = {}
    for name in view.ARMS:
        solved = name in ('pair', 'central')
        row = dict(resets=82 if name == 'pair' else 84, here=5,
                   wire=113 if name == 'pair' else 0, hits=7 if solved else 3,
                   commands='01'*16, path=[start]*31+[goal if solved else start],
                   errors=0 if solved else 288)
        if name == 'silent':
            row.update(commands=None, errors=None, path=[])
        rows[name] = row
    return dict(batch=73, target=2, layouts=12, budget=84, packet_bytes=113, rows=rows,
                source_a=board(lambda y, x: bit(0, y)),
                source_b=board(lambda y, x: bit(1, y)),
                check=board(lambda y, x: str(int(y in (0, 2, 4, 7, 9, 11)))),
                relation=board(lambda y, x: bit(x % 2, (y-6*(x % 4)) % 24)),
                start=start, goal=goal, secret='</script>')


def _render(record):
    with patch.object(Path, 'write_text') as out:
        view.build(record, 'offline.html')
    return out.call_args.args[0]


class ShareView(TestCase):
    def test_whitelist(self):
        record = _fixture()
        record['rows']['pair']['witness'] = '</script>'
        page = _render(record)
        self.assertEqual(page.count('</script>'), 1)
        self.assertNotIn('/* RECORD */', page)
        self.assertNotIn('<script src=', page)
        data = json.loads(page.split('const data=')[1].split(';')[0])
        del record['secret'], record['rows']['pair']['witness']
        self.assertEqual(data, record)

    def test_invalid(self):
        for fields in [dict(target=13), dict(batch=False), dict(check='0'*576),
                       dict(source_b='</script>'), dict(start='0'*575)]:
            with self.subTest(fields=fields), self.assertRaises(ValueError):
                _render(dict(_fixture(), **fields))
        for fields in [dict(hits=13), dict(here=99), dict(errors=3), dict(commands=None),
                       dict(commands='0'*31), dict(path=[]), dict(path=['X'*576]*32)]:
            record = _fixture()
            record['rows']['pair'].update(fields)
            with self.subTest(fields=fields), self.assertRaises(ValueError):
                _render(record)

    @skipUnless(shutil.which('node'), 'Node required to exercise the UI')
    def test_switch_goals(self):
        record = dict(_fixture(), horizontal='1'*576, earlier=[], repairs=[])
        rows = record['rows']
        rows.update(ties_a=rows['central'].copy(), ties_b=rows['central'].copy())
        for target, spare in [(10, 6), (11, 3)]:
            case = _fixture()
            case.update(target=target, batch=target+81)
            for field in ('source_a', 'source_b', 'relation', 'check'):
                del case[field]
            local = case['rows']
            local.update(ties_a=dict(local['a'], here=6), ties_b=dict(local['b'], here=6))
            for key, row in local.items():
                row.update(cpu_ms=1000, spare_before=int(key.startswith('ties_')))
            local['pair'].update(spare_before=spare, here=8)
            record['repairs'].append(case)
        self._exercise(record, """
          assert.equal($('example').children.length,3);
          assert.equal($('example').value,'0');
          assert.equal($('spareHeader').hidden,true);
          $('toggle').onclick();$('play').onclick();tick();
          for(const i of [1,2]){
            $('example').value=String(i);$('example').onchange();
            assert.equal(tick,null);assert.equal(frame,32);
            assert.equal($('inspector').hidden,true);
            assert.equal($('intervention').hidden,true);
            assert.equal($('spareHeader').hidden,false);
            assert.equal($('ledger').children[0].children[2].textContent,i===1?'6':'3');
            assert.equal($('ledger').children[6].children[2].className,'low');
            assert.equal($('ledger').children[7].children[2].textContent,'1');
            assert.equal($('compare').value,'ties_b');
            assert.equal($('second').textContent,'A with ties');
            assert.match($('result').textContent,/A with ties 288 cells off/);
            assert.equal($('delta0').textContent,'Goal reached');
            $('play').onclick();tick();assert.equal(frame,1);
          }
          $('example').value='0';$('example').onchange();
          assert.equal(tick,null);assert.equal(frame,32);
          assert.equal($('inspector').hidden,false);
          assert.equal($('intervention').hidden,false);assert.equal(keepB,true);
          assert.equal($('compare').value,'b');assert.equal($('second').textContent,'A alone');
          assert.equal($('spareHeader').hidden,true);
          assert.equal($('ledger').children.length,8);
        """)
        record['repairs'][1]['rows']['a']['spare_before'] = -1
        with self.assertRaises(ValueError):
            _render(record)

    @skipUnless(shutil.which('node'), 'Node required to exercise the UI')
    def test_optional_batch_cpu(self):
        record = _fixture()
        for row in record['rows'].values():
            row['cpu_ms'] = 12552
        record['rows']['central']['cpu_ms'] = 0
        self._exercise(record, """
          assert.equal($('cpuHeader').hidden,false);
          assert.match($('cap').textContent,/Batch CPU cap 90 seconds/);
          assert.equal($('ledger').children[0].children[6].textContent,'12.55');
          assert.equal($('ledger').children[5].children[6].textContent,'0.00');
          assert.equal($('ledger').children[0].children[7].textContent,'7 / 12');
        """)
        del record['rows']['central']['cpu_ms']
        self._exercise(record, """
          assert.equal($('cpuHeader').hidden,true);
          assert.equal($('ledger').children[0].children.length,7);
        """)
        record['rows']['a']['cpu_ms'] = -1
        with self.assertRaises(ValueError):
            _render(record)

    @skipUnless(shutil.which('node'), 'Node required to exercise the UI')
    def test_follow_up_comparisons(self):
        record = _fixture()
        rows = record['rows']
        rows['ties_a'] = dict(rows['central'], hits=11)
        rows['ties_b'] = dict(rows['b'], hits=8)
        self._exercise(record, """
          assert.equal($('tiesNote').hidden,false);
          assert.equal($('ledger').children.length,8);
          assert.equal($('ledger').children[6].children[0].textContent,'A with ties');
          assert.equal($('ledger').children[7].children[6].textContent,'8 / 12');
          assert.deepEqual($('compare').children.map(o=>o.value),
                           ['b','silent','direct','central','ties_a','ties_b']);
          $('compare').value='ties_a';$('compare').onchange();
          assert.equal($('delta2').textContent,'Goal reached');
          $('compare').value='ties_b';$('compare').onchange();
          assert.match($('result').textContent,/B with ties 288 cells off/);
          assert.equal($('delta1').textContent,'288 cells from goal');
        """)
        rows['ties_b']['errors'] = 0
        with self.assertRaises(ValueError):
            _render(record)

    @skipUnless(shutil.which('node'), 'Node required to exercise the UI')
    def test_controls_and_diagnostics(self):
        self._exercise(_fixture(), """
          assert.equal(frame,32);
          assert.equal($('delta0').textContent,'Goal reached');
          assert.equal($('delta1').textContent,'288 cells from goal');
          assert.equal($('ledger').children.length,6);
          assert.equal($('ledger').children[0].children[5].textContent,'84');
          $('first').onclick(); assert.equal(frame,0);
          $('next').onclick(); assert.equal($('action0').textContent,'↔ Horizontal');
          key({key:'ArrowRight',target:{tagName:'BODY'},preventDefault(){}});
          assert.equal($('action2').textContent,'↕ Vertical');
          $('prev').onclick();assert.equal(frame,1);
          $('move').value='31';$('move').oninput();assert.equal(frame,31);
          $('play').onclick();$('speed').onchange();tick();assert.equal(frame,32);
          assert.equal(tick,null);
          $('play').onclick();tick();assert.equal(frame,1);
          $('play').onclick();assert.equal(tick,null);
          $('compare').value='silent';$('compare').onchange();
          assert.equal($('delta2').textContent,'No plan');
          $('last').onclick();$('compare').value='central';$('compare').onchange();
          assert.equal($('delta2').textContent,'Goal reached');
          assert.equal($('column').children.length,24);
          assert.equal(count('A'),12);assert.equal(count('B'),12);
          assert.equal(noMatch('A'),12);assert.equal(noMatch('B'),12);
          for(let i=0;i<24;i++){
             $('map').onclick({clientX:10+24*i+12});
             assert.equal($('column').value,String(i));
             assert.equal($('selection').textContent,'Rule '+(i%2?'B':'A')+' · shift '+6*(i%4));
             assert.equal($('patterns').children.length,10);
             assert.equal($('patterns').children.filter(e=>e.className.includes('chosen')).length,1);
          }
          assert.equal($('forward').disabled,true);
          $('back').onclick();assert.equal($('column').value,'22');
          $('column').value='0';$('column').onchange();assert.equal($('back').disabled,true);
          $('forward').onclick();assert.equal($('column').value,'1');
          assert.equal(frame,32);
        """)

    @skipUnless(shutil.which('node'), 'Node required to exercise the UI')
    def test_ambiguity_and_unrelated_column(self):
        record = _fixture()
        record['source_b'] = record['source_a']
        self._exercise(record, """
          choose(0);assert.equal($('selection').textContent,'No unique fit');
          assert.match($('explain').textContent,/2 candidates match/);
          choose(1);assert.match($('explain').textContent,/Every candidate/);
          assert.match($('counts').textContent,/24 unresolved/);
        """)

    def test_interactive_data_limits(self):
        record = dict(_fixture(), horizontal='1'*576, earlier=[])
        record['relation'] = '1'*576
        data = view._data(record)
        self.assertEqual(data['relation'], record['check'])
        for changes in [dict(horizontal='x'*576), dict(earlier=[1]), dict(earlier=None)]:
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                view._data(dict(record, **changes))

    @staticmethod
    def _forecasts(record):
        import numpy as np
        from spectrum_columns import Library
        from spectrum_demo import _replay

        def field(bits):
            return np.array(list(bits), 'u1').reshape(24, 24).astype(bool)

        def bits(board):
            return ''.join(map(str, board.astype('u1').ravel()))

        known = np.ones((24, 24, 2), bool)
        known[..., 1] = field(record['check'])
        values = np.zeros_like(known)
        values[..., 0] = field(record['horizontal'])
        values[..., 1] = known[..., 1] & (field(record['relation']) ^ values[..., 0])
        paths = []
        for keep in (True, False):
            if record.get('composition') == 'xor':
                from spectrum_xor import Bank
                if keep:
                    lib = Bank([field(record[k]) for k in ('source_a', 'source_b')], [])
                elif 'earlier' in record:
                    lib = Bank([field(record['source_a'])], list(map(field, record['earlier'])))
                    if list(map(set, lib._patterns())) != list(map(set, record['fallback'])):
                        raise AssertionError('Fallback differs from A’s independent history')
                else:
                    # Handcrafted banks exercise empty, tied, and duplicate candidates.
                    lib = Library()
                    lib._patterns = lambda: (np.array(sorted(set(col)), np.uint32)
                                             for col in record['fallback'])
            else:
                lib = Library()
                sources = [record['source_a'], *record['earlier']]
                if keep:
                    sources.append(record['source_b'])
                for src in sources:
                    lib.add_columns(field(src), np.ones(24, bool))
            model, counts = lib.infer(known, values)
            path = _replay(model, field(record['start']), map(int, record['rows']['pair']['commands']))
            paths.append(dict(path=list(map(bits, path)), matches=counts.tolist()))
        return paths

    @skipUnless(shutil.which('node'), 'Node required to exercise the UI')
    def test_live_withdrawal_matches_library_and_independent_simulator(self):
        record = _fixture()
        record['horizontal'] = '0110'*144
        # Duplicate evidence must leave a unique rule unique.
        record['earlier'] = [record['source_a']]
        record['start'] = '0100010010001000'*36
        record['rows']['pair']['commands'] = '1100'*8

        paths = self._forecasts(record)
        self.assertNotEqual(paths[0]['path'], paths[1]['path'])
        record['rows']['pair']['path'] = paths[0]['path']
        record['goal'] = paths[0]['path'][-1]
        for row in record['rows'].values():
            if row['path']:
                row['errors'] = sum(a != b for a, b in zip(record['goal'], row['path'][-1]))
        self._exercise(record, 'const expected='+json.dumps(paths)+';'+"""
          assert.equal($('intervention').hidden,false);
          assert.deepEqual(trial.path,expected[0].path);
          assert.deepEqual(trial.matches,expected[0].matches);
          assert.equal(trial.first,0);
          assert.equal($('jump').disabled,true);
          $('toggle').onclick();
          assert.deepEqual(trial.path,expected[1].path);
          assert.deepEqual(trial.matches,expected[1].matches);
          assert.match($('evidence').textContent,/12 columns lost/);
          assert.equal($('jump').disabled,false);
          $('jump').onclick();
          assert.equal(frame,trial.first);
          assert.match($('difference').textContent,/wrong at move/);
          $('testMove').value='31';$('testMove').oninput();
          assert.equal($('move').value,'31');
          $('testPlay').onclick();tick();assert.equal(frame,32);assert.equal(tick,null);
          $('toggle').onclick();
          assert.deepEqual(trial.path,expected[0].path);
          assert.match($('difference').textContent,/Exact match at move 32/);
        """)

    def test_invalid_xor_fallback(self):
        record = dict(_fixture(), composition='xor', horizontal='1'*576)
        for bank in [None, [], [0]*24, [[-1]]*24, [[1 << 24]]*24,
                     [[True]]*24, [['</script>']]*24]:
            with self.subTest(bank=bank), self.assertRaises(ValueError):
                view._data(dict(record, fallback=bank))

    @skipUnless(shutil.which('node'), 'Node required to exercise the UI')
    def test_joint_xor_and_withdrawal(self):
        # All sixteen shift pairs give distinct fingerprints on the six checks.
        a, b = '011001110011001010111111', '011010110000011011110100'
        target = ''.join(str(int(a[(r-6*(c%4))%24] != b[(r-6*(c//4%4))%24]))
                         for r in range(24) for c in range(24))
        words = [int(target[c::24][::-1], 2) for c in range(24)]
        # Empty, duplicated and tied candidates, including wrong direct signs.
        bank = [([], [word, word], [word ^ 2, word], [word ^ 1, word ^ 4])[c%4]
                for c, word in enumerate(words)]
        record = dict(_fixture(), composition='xor', fallback=bank,
                      source_a=''.join(x*24 for x in a), source_b=''.join(x*24 for x in b),
                      start='0100010010001000'*36, relation=target, horizontal='0110'*144)
        path = self._forecasts(record)[0]['path']
        record['rows']['pair']['path'] = path
        record['goal'] = path[-1]
        for row in record['rows'].values():
            if row['path']:
                row['errors'] = sum(a != b for a, b in zip(record['goal'], row['path'][-1]))
        report = self.verify_example(record)
        self.assertEqual(report['supported_with_B'], 24)
        self.assertEqual(report['supported_without_B'], 6)
        self.assertGreater(report['total_errors'], 0)
        self._exercise(record, """
          for(let c=0;c<24;c++){
            choose(c);
            assert.equal($('selection').textContent,'Shifts '+6*(c%4)+' ⊕ '+6*(Math.floor(c/4)%4));
            assert.equal($('patterns').children.length,18);
            assert.equal($('patterns').children.filter(e=>e.className.includes('chosen')).length,1);
          }
          $('toggle').onclick();
          assert.match($('evidence').textContent,/18 columns lost/);
          assert.deepEqual(trial.matches,Array(6).fill([0,1,2,0]).flat());
        """)

    def verify_example(self, record):
        """Check a scored mixed target in Node against two fresh Python runs."""
        forecasts = self._forecasts(record)
        self.assertEqual(forecasts[0]['path'], record['rows']['pair']['path'])
        self._exercise(record, 'const expected='+json.dumps(forecasts)+';'+"""
          assert.equal($('intervention').hidden,false);
          assert.deepEqual(trial.path,expected[0].path);
          assert.deepEqual(trial.matches,expected[0].matches);
          assert.equal(trial.first,0);
          $('toggle').onclick();
          assert.deepEqual(trial.path,expected[1].path);
          assert.deepEqual(trial.matches,expected[1].matches);
          $('toggle').onclick();
          assert.deepEqual(trial.path,data.rows.pair.path);
          if(data.repairs?.length){
            for(const [index,item] of data.repairs.entries()){
              $('example').value=String(index+1);$('example').onchange();
              assert.equal($('inspector').hidden,true);
              assert.equal($('intervention').hidden,true);
              assert.equal($('delta0').textContent,'Goal reached');
              assert.equal($('ledger').children[0].children[2].textContent,String(item.rows.pair.spare_before));
              for(let slot=1;slot<=2;slot++){
                const solo=item.rows[slot===1?'ties_a':'ties_b'];
                assert.ok(solo.errors>0);
                assert.equal($('delta'+slot).textContent,solo.errors+' cells from goal');
              }
              for(let i=0;i<32;i++){
                seek(i+1);
                const expected=item.rows.pair.commands[i]==='0'?'↔ Horizontal':'↕ Vertical';
                assert.equal($('action0').textContent,expected);
              }
            }
            $('example').value='0';$('example').onchange();
            assert.deepEqual(trial.path,data.rows.pair.path);
          }
        """)
        supported = [sum(k == 1 for k in f['matches']) for f in forecasts]
        errors = [sum(a != b for a, b in zip(s, t))
                  for s, t in zip(forecasts[0]['path'], forecasts[1]['path'])]
        return dict(supported_with_B=supported[0], supported_without_B=supported[1],
                    first_error=next((i for i, n in enumerate(errors, 1) if n), None),
                    final_errors=errors[-1], total_errors=sum(errors))

    def _exercise(self, record, checks):
        markup, script = _render(record).split('<script>')
        ids = re.findall(r'\bid="([^"]+)"', markup)
        self.assertEqual(len(ids), len(set(ids)))
        js = """
        const assert=require('node:assert/strict');
        class Element {
          constructor(){this.style={};this.children=[];this.props={}}
          setAttribute(k,v){this.props[k]=v}
          replaceChildren(...children){this.children=children}
          appendChild(child){this.children.push(child)}
          getContext(){return {clearRect(){},fillRect(){},strokeRect(){},beginPath(){},arc(){},stroke(){}}}
          getBoundingClientRect(){return {left:10,width:576}}
        }
        const nodes=Object.fromEntries(IDS.map(k=>[k,new Element()]));
        nodes.compare.value='b';nodes.speed.value='400';
        let key,tick=null;
        const document={getElementById(k){assert.ok(nodes[k],k);return nodes[k]},
          createElement(){return new Element()},addEventListener(k,fn){key=fn}};
        function setInterval(fn){assert.equal(tick,null);tick=fn;return 1}
        function clearInterval(){tick=null}
        """
        source = js.replace('IDS', json.dumps(ids))+script.split('</script>')[0]+checks
        result = subprocess.run(['node'], input=source, text=True, capture_output=True, timeout=45)
        self.assertEqual(result.returncode, 0, result.stderr[-2500:])


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description='Check offline playback on a saved example')
    parser.add_argument('record', type=Path)
    args = parser.parse_args()
    report = ShareView().verify_example(json.loads(args.record.read_text(encoding='utf-8')))
    print(json.dumps(report, indent=2))
