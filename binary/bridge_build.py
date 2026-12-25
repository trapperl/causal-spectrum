"""Build a local, self-contained control lab from the first scored checkpoint."""
import argparse
import json
from pathlib import Path

import bridge_model
import bridge_sessions
import bridge_train
import bridge_transfer

BASE = Path(__file__).parent


def comparison():
    """Rebuild the 32 exogenous inputs in follow-up block 0, with no answer keys."""
    root = bridge_train.ROOT/'adapt'
    cp = bridge_model.Controller.load(root/'model.json').model
    train, test, n = bridge_transfer.TRAIN, bridge_transfer.TEST, bridge_train.N
    learned, truth, sw = bridge_sessions.panel(train)
    original = cp['bank']
    banks = bridge_transfer.bank_data(cp, truth, sw, train, 0)
    if cp['bank'] != original or learned != cp['lamps']:
        raise ValueError('Saved follow-up calibration changed')
    cp['restricted'] = {k: v['restricted'] for k, v in banks.items()}
    rng = bridge_sessions.stream(test, 71)
    kicks = rng.uniform(.2, .55, (n, 2))*rng.choice([-1, 1], size=(n, 2))
    noise = bridge_sessions.stream(test, 73).normal(size=(n, 261, 4))*bridge_sessions.SENSOR
    puzzles = bridge_sessions.puzzles(truth, sw, bridge_sessions.stream(test, 75), n)
    motor = bridge_sessions.wiring(bridge_sessions.stream(test, 72), 1, n, 260)
    lamps = bridge_sessions.wiring(bridge_sessions.stream(test, 74), 0, n, 64)
    cases = [dict(noise=noise[i].tolist(), impulse=kicks[i].tolist(),
                  rig=motor[i].tolist(), lamps=lamps[i].tolist(),
                  puzzles=puzzles[:, i].tolist()) for i in range(n)]
    return dict(model=cp, fixture=dict(truth=truth.tolist(), switches=sw.tolist(),
                                       shapes=bridge_sessions.SHAPES, cases=cases))


def bundle():
    model = bridge_model.Controller.load(bridge_train.ROOT/'model.json').model
    # Keep the same circuit for every interactive comparison. Transfer just
    # the first follow-up's four histories across checkpoints.
    bank = bridge_model.Controller.load(bridge_train.ROOT/'adapt/model.json').model['bank']
    model['bank'] = bank
    learned, truth, switches = bridge_sessions.panel(bridge_train.SEED)
    if learned != model['lamps']:
        raise ValueError('Lamp calibration does not match the first checkpoint')
    data = dict(model=model, comparison=comparison(), fixture=dict(truth=truth.tolist(), switches=switches.tolist(),
                                         shapes=bridge_sessions.SHAPES))
    runtime = '\n'.join((BASE/f'bridge_{name}.js').read_text() for name in ('rig', 'engine'))
    return json.dumps(data, allow_nan=False, separators=(',', ':')).replace('<', r'\u003c'), runtime


def build(output):
    data, js = bundle()
    page = (BASE/'bridge_lab.html.in').read_text()
    for key, text in [('/* DATA */', data), ('/* ENGINE */', js)]:
        if page.count(key) != 1:
            raise ValueError('Template marker missing or duplicated')
        page = page.replace(key, text)
    output.write_text(page, encoding='utf-8')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    build(parser.parse_args().output)
