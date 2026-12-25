"""Exercise score aggregation, timeout redaction and playback without a GUI."""
import json
from pathlib import Path
import shutil
import subprocess
import unittest
from unittest.mock import Mock

import duel_replay as duel


def example():
    start, goal = '01'*288, '10'*288
    arms = {key: dict(commands='01'*16, frames=[start]*31+[goal], ms=100, late=False)
            for key in duel.ARMS}
    arms['transformer_1']['frames'][-1] = start
    arms['transformer_2']['fallback'] = True
    arms['transformer_3']['late'] = True
    return dict(seed=3, start=start, goal=goal, arms=arms)


def page(row):
    written = Mock()
    from unittest.mock import patch
    with patch.object(Path, 'write_text', written):
        duel.build([row], Path('replay.html'), starts=[10, 11, 12])
    return written.call_args.args[0].split('<script>')[1].split('</script>')[0]


class Replay(unittest.TestCase):
    def test_input(self):
        row = example()
        row['arms']['basic']['commands'] = '</script>'
        with self.assertRaises(ValueError):
            page(row)
        row = example()
        row['arms']['basic']['frames'].pop()
        with self.assertRaises(ValueError):
            page(row)

    def test_suppress_timeout(self):
        row = example()
        js = page(row)
        obj = json.loads(js.split('const data=')[1].split(';')[0])
        arms = obj['worlds'][0]['arms']
        self.assertNotIn('commands', arms['transformer_3'])
        self.assertNotIn('frames', arms['transformer_3'])
        self.assertIn('frames', arms['transformer_2'])

    @unittest.skipUnless(shutil.which('node'), 'Node required for scripted controls')
    def test_actions(self):
        mock = """
        const assert=require('node:assert/strict');
        const c={clearRect(){},strokeRect(){},fillRect(){}};
        class Element {
          constructor(){this.nodes={};this.style={setProperty(){}}}
          setAttribute(){} replaceChildren(){} append(){} add(){}
          getContext(){return c}
          cloneNode(){return new Element()}
          querySelector(k){return this.nodes[k]??=new Element()}
        }
        const root=new Element(), Option=class {};
        const document={getElementById:k=>root.querySelector(k),createElement:()=>new Element(),
                        addEventListener(){}};
        root.querySelector('panel').content={firstElementChild:new Element()};
        let tick;
        function setInterval(fn){tick=fn;return 1}
        function clearInterval(){tick=null}
        """
        test = """
        assert.equal(unpack(worlds[0].start),'01'.repeat(288));
        assert.equal(panels[0].q('.metric').textContent,'Exact goal');
        assert.equal(panels[1].q('.metric').textContent,'576 cells off');
        assert.equal(outcome(worlds[0]),'left');
        select(0,2);
        assert.equal(outcome(worlds[0]),'both');
        assert.match(panels[1].q('small').textContent,/Fallback/);
        select(0,3);
        assert.equal(panels[1].q('.late').hidden,false);
        assert.equal(stats('transformer_3')[0],'0 / 1');
        play();assert.equal(move,0);
        tick();assert.equal(move,1);play();assert.equal(timer,null);
        seek(31);play();tick();assert.equal(move,32);assert.equal(timer,null);
        """
        subprocess.run(['node'], input=mock+page(example())+test, text=True, check=True)


if __name__ == '__main__':
    unittest.main()
