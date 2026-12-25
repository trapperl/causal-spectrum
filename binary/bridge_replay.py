"""Record live JS sensor readings. Replay through one Python controller offline."""
import argparse
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import bridge_adapt
import bridge_build
import bridge_model
from bridge_train import ROOT, write


def record(seed=5, mode='adapt', profile='matched'):
    data, engine = bridge_build.bundle()
    source = 'const DATA='+data+';\n'+engine+'\n'
    source += 'const options='+json.dumps([mode, seed, profile])+';\n'
    source += """
const log={};
for(const kind of ['rig','lamps']){
  const s=Bridge.start(DATA,kind,...options), events=[];
  while(!s.done){
    Bridge.step(s);
    const e=s.last;
    events.push([e.seen,e.goal??(s.t-1),e.remaining??null,e.switches??null,e.command,
                 Math.round(e.p*4096),e.after,e.evidence]);
  }
  log[kind]={events,score:kind==='rig'?Number(s.success):s.wins};
}
console.log(JSON.stringify(log));
"""
    result = subprocess.run(['node'], input=source, capture_output=True, text=True,
                            check=True, timeout=30)
    return dict(seed=seed, mode=mode, profile=profile, **json.loads(result.stdout))


def replay(controller, kind, log, mode):
    controller.start(kind, modes=(mode,))
    decisions = []
    for i, event in enumerate(log['events']):
        state, goal, remaining, switches, expected, prob, after, evidence = event
        target = (goal, remaining) if kind == 'lamps' else goal
        decision = controller.decide(state, target, setting=switches)
        symbol = controller.update(after)
        if (decision['command'], decision['probability']*bridge_model.Q, symbol) != (
                expected, prob, evidence):
            raise ValueError(f'{kind} disagreement at command {i+1}')
        decisions.append(decision)
    return decisions


def audit(session):
    cp = bridge_model.Controller.load(ROOT/'model.json').model
    cls = bridge_model.Controller
    if session['mode'] == 'adapt':
        cp['bank'] = cls.load(ROOT/'adapt/model.json').model['bank']
        cls = bridge_adapt.Adaptive
    agent = cls(cp)
    raw = agent.dumps()
    def run(device, kind):
        return replay(device, kind, session[kind], session['mode'])

    first = run(agent, 'rig')
    lamps = run(agent, 'lamps')
    if first != run(agent, 'rig') or agent.dumps() != raw:
        raise ValueError('Control changed after switching environments')
    with TemporaryDirectory() as directory:
        path = Path(directory)/'controller.json'
        path.write_text(agent.dumps())
        restored = cls.load(path)
        if lamps != run(restored, 'lamps') or first != run(restored, 'rig'):
            raise ValueError('Control changed after restart')
    return dict(rig_commands=len(first), lamp_commands=len(lamps),
                settled=bool(session['rig']['score']), goals=session['lamps']['score'],
                replay_after_switch=True, replay_after_restart=True)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--record', type=Path, help='Record and verify a new copy with Node')
    args = cli.parse_args()
    workflow = record() if args.record else json.loads((ROOT/'workflow.json').read_text())
    print(json.dumps(audit(workflow)))
    if args.record:
        write(args.record, workflow)
