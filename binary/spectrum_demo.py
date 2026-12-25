"""Two independent memories, one portable relationship and four planning horizons.

This module is the environment and evaluator. The model never receives its
hidden maps, random seeds or the word used to make a reachable target.
"""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

import spectrum
import table130
import world126

SEED = 240001
TABLE = Path(__file__).resolve().parents[1]/'results/130-forest/model.u16'


def _bits(seed, role, shape=(24, 24)):
    return np.random.default_rng([seed, role]).integers(2, size=shape, dtype='u1').astype(bool)


def _layout(seed, role):
    """Independent sign fields. Only the command relationship travels."""
    horizontal = _bits(seed, role)
    relation = _bits(seed, 0)
    if role == 2:  # The recipient's older layout has a different relationship.
        relation[2, ::2] ^= True
    return np.stack((horizontal, horizontal ^ relation), axis=-1)


def _replay(links, start, commands):
    x = start[None].astype('u1')
    path = []
    for bit in commands:
        x = world126.step(x, links[None], int(bit))
        path.append(x[0])
    return np.array(path, dtype=bool)


def _learn(world, layout, transfer=False):
    probes = []
    while (question := world.next_probe(allow_transfer=transfer)) is not None:
        cmd, board = question
        reply = _replay(layout, board, (cmd,))[0]
        gained = world.observe(cmd, board, reply)
        if not gained:
            raise RuntimeError('Question supplied no new evidence')
        probes.append(dict(command=cmd, phase=int(np.argwhere(board)[0, 1-cmd] % 4),
                           new=gained))
    return probes


def _challenge(seed, role):
    start = np.zeros((24, 24), bool)
    start.flat[np.random.default_rng([seed, role]).permutation(576)[:144]] = True
    return start, tuple(map(int, _bits(seed, role+1, 32)))


def _retained(memory, name, layout, seed, role):
    start, commands = _challenge(seed, role)
    forecast = memory.world(name).resolve().forecast(start, commands)
    return bool(np.array_equal(forecast, _replay(layout, start, commands)))


def teach(path, seed):
    """The sender has access only to its source layout's replies."""
    source = _layout(seed, 1)
    sender = spectrum.Memory()
    probes = _learn(sender.world('source'), source)
    packet = sender.world('source').export_rule()
    saved = sender.dumps()
    restored = spectrum.Memory.loads(saved)
    retained = _retained(restored, 'source', source, seed, 10)
    with path.open('xb') as f:
        f.write(packet)
    return dict(source_boards=len(probes), memory_bytes=len(saved), packet_bytes=len(packet),
                source_replay=retained, rule_id=packet[-32:].hex())


def _score(snapshot, actual, start, goal, steps):
    # The planner sees only a start, goal and horizon. Execute its actions
    # against the actual environment even when its own forecast misses.
    plan = snapshot.plan(start, goal, steps)
    forecast = snapshot.forecast(start, plan.commands)
    np.testing.assert_array_equal(forecast[-1], plan.end)
    observed = _replay(actual, start, plan.commands)
    return dict(commands=''.join(map(str, plan.commands)), expanded=plan.expanded,
                predicted_distance=plan.distance,
                actual_distance=int((observed[-1] != goal).sum()),
                wrong_forecast_cells=int((forecast != observed).sum()),
                reached=bool(np.array_equal(observed[-1], goal)))


def receive(path, seed):
    """The only sender input is the packet, which contains no board history."""
    prior = _layout(seed, 2)
    actual = _layout(seed, 3)
    receiver = spectrum.Memory()
    old = receiver.world('prior')
    prior_boards = _learn(old, prior)
    target = receiver.world('target')
    old_id = target.offer(old.export_rule())
    shared_id = target.offer(path.read_bytes())
    probes = _learn(target, actual, transfer=True)
    status = target.status()
    saved = receiver.dumps()
    receiver = spectrum.Memory.loads(saved)
    target = receiver.world('target')
    if status != target.status():
        raise RuntimeError('Evidence changed on restart')
    current = target.resolve(allow_transfer=True)
    start, witness = _challenge(seed, 20)
    trajectory = _replay(actual, start, witness)

    # A local predictor with the exact same target readings, no packet.
    known, positive = target.observations()
    weights = np.frombuffer(TABLE.read_bytes(), '<u2').reshape(3, -1)
    q = table130.infer(known, positive, weights)[0]
    local = spectrum.Snapshot(q >= table130.Q//2, known, None)
    # Each search starts from scratch, receiving only its own final goal.
    # Evaluate the long horizon first. Earlier targets cannot guide it.
    goals = {}
    for steps in (32, 24, 16, 8):
        goal = trajectory[steps-1]
        goals[str(steps)] = dict(local_table=_score(local, actual, start, goal, steps),
                                 combined=_score(current, actual, start, goal, steps))

    # Check withdrawal before collecting any additional direct evidence.
    target.withdraw(shared_id)
    blocked = False
    try:
        target.resolve(allow_transfer=True)
    except spectrum.NeedObservation:
        blocked = True
    np.testing.assert_array_equal(known, target.observations()[0])
    np.testing.assert_array_equal(positive, target.observations()[1])
    extra = _learn(target, actual)
    strict = target.resolve()
    return dict(prior_boards=len(prior_boards), target_probes=probes, status=status,
                prior_id=old_id, offered_id=shared_id, receiver_bytes=len(saved),
                memory_digest=sha256(saved).hexdigest(), goals=goals,
                withdrawal_requires_evidence=blocked,
                extra_boards_for_direct_map=len(extra),
                unconfirmed_sign_errors=int((current.links != strict.links).sum()),
                prior_replay=_retained(receiver, 'prior', prior, seed, 30),
                direct_map_replay=_retained(receiver, 'target', actual, seed, 40))


def demo(seed=SEED):
    with TemporaryDirectory() as tmp:
        path = Path(tmp)/'rule.csr'
        sender = teach(path, seed)
        receiver = receive(path, seed)
    return dict(seed=seed, sender=sender, receiver=receiver)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('action', nargs='?', choices=('demo', 'teach', 'receive'), default='demo')
    p.add_argument('packet', type=Path, nargs='?')
    p.add_argument('--seed', type=int, default=SEED)
    args = p.parse_args()
    if (args.action == 'demo') != (args.packet is None):
        p.error('Provide a packet path for teach or receive only')
    result = (demo(args.seed) if args.action == 'demo'
              else dict(teach=teach, receive=receive)[args.action](args.packet, args.seed))
    print(json.dumps(result, sort_keys=True, indent=2))
