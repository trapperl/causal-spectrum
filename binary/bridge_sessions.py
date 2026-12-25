"""Training and evaluation fixtures. The controller never receives the wiring tape."""
import numpy as np

import bridge_model as model
import bridge_rig as rig
import world_experiment as world

SHAPES = ('1111', '1010101', '110011', '1001001')
SENSOR = np.array([.002, .002, .02, .02])
NTRAIN = 128


def stream(seed, part):
    return np.random.default_rng([51823, seed, part])


def wiring(rng, pattern, n, length, gap=1):
    """Independent renewal processes. Bursts have three or four swapped commands."""
    out = np.zeros((n, length), dtype=int)
    if pattern is None:
        return out
    impulse = np.array(list(SHAPES[pattern]), dtype=int)
    for row in out:
        i = int(rng.integers(4, 29))
        while i < length:
            row[i:i+len(impulse)] = impulse[:length-i]
            i += len(impulse)+gap*int(rng.integers(15, 38))
    return out


def panel(seed):
    data = world.draw(seed, 1)
    x = data['train']
    y = np.take_along_axis(data['truth'], x, axis=2)
    learned = model.fit_lamps(x, y)
    truth = data['truth'][0].T.reshape(16, 16, 4)
    switches = data['reserved'][0, ::16]//16
    return learned, truth, switches


def practice(checkpoint, truth, switches, kind, seed, pattern, part, length=NTRAIN):
    """Cleanly separate requested action from executed action in the calibration log."""
    key = 10*part+(0 if kind == 'rig' else 3)
    tape = wiring(stream(seed, key), pattern, 1, length)[0]
    rng = stream(seed, key+1)
    if kind == 'lamps':
        menu = np.setdiff1d(np.arange(16), switches)
        setting = rng.choice(menu, length)
        state = rng.integers(16, size=length)
        command = rng.integers(4, size=length)
        observed = truth[setting, state, command ^ tape]
        predictions = model.forecast(checkpoint, kind, state, command, setting)
    else:
        # Independent reset probes near the upright position.
        noise = rng.normal(size=(2, length, 4))*SENSOR
        start = rng.uniform(-1., 1., (length, 4))*[.12, .12, .8, .8]
        command = rng.integers(1, 21, length)*rng.choice([-.25, .25], length)
        observed = rig.plant(start, command*(1-2*tape))+noise[1]
        predictions = model.forecast(checkpoint, kind, start+noise[0], command)
    return model.evidence(model.errors(kind, predictions, observed)), tape


def train(dynamics, seed, pattern):
    lamps, truth, switches = panel(seed)
    checkpoint = dict(format='bridge-v1', rig=dynamics, lamps=lamps)
    memory = {}
    for index, kind in enumerate(('rig', 'lamps')):
        first, second = [practice(checkpoint, truth, switches, kind, seed, pattern, p)[0]
                         for p in (1, 2)]
        shuffled = stream(seed, 90+index).permutation(first)
        memory[kind] = dict(first=model.counts(first), shuffled=model.counts(shuffled),
                            second=model.counts(second))
    memory['shared'] = model.combine(memory['rig']['first'], memory['lamps']['first'])
    checkpoint['memory'] = memory
    return checkpoint, truth, switches


def puzzles(truth, switches, rng, n):
    """Draw a reachable two-press goal without disclosing either witness action."""
    table = []
    for setting in switches:
        for start in range(16):
            one = truth[setting, start]
            two = truth[setting, one].ravel()
            valid = two[(two != start) & ~np.isin(two, one)]
            if len(valid):
                table.append((int(setting), start, valid))
    if not table:
        raise ValueError('No eligible two-press goals')
    out = np.empty((32, n, 3), int)
    for row in out.reshape(-1, 3):
        sw, x, valid = table[int(rng.integers(len(table)))]
        row[:] = sw, x, rng.choice(valid)
    return out


def tilt(state):
    return np.abs((np.stack([state[..., 0], state[..., 0]+state[..., 1]], -1)+np.pi)
                  % (2*np.pi)-np.pi).max(axis=-1)


def run_rig(agent, noise, tape, kick, record=None):
    n, length = tape.shape
    shape = (len(agent.modes), n)
    state = np.broadcast_to([np.pi, 0., 0., 0.], shape+(4,)).copy()
    live = np.ones(shape, bool)
    settled = live.copy()
    overspeed = np.zeros(shape, bool)
    for t in range(length):
        if t == 80:
            state[..., 2:] += kick*live[..., None]
        before = state+noise[:, t]
        reverse = tape[:, t]
        command, p = agent.act(before, t, oracle=reverse if 'oracle' in agent.modes else None)
        actual = command*(1-2*reverse)
        after = rig.plant(state, actual)
        symbol = agent.observe(after+noise[:, t+1])
        if record is not None:
            record(t, before, command, p, actual, after+noise[:, t+1], symbol)
        state = np.where(live[..., None], after, state)
        v, w = state[..., 2], state[..., 3]
        fast = np.maximum.reduce([abs(v), abs(w), abs(v+w)]) > 25
        overspeed |= fast
        live &= ~fast
        if t >= 159:
            angle = tilt(state)
            live &= angle <= .35
            if t >= 210:
                settled &= angle <= .08
    return dict(hits=(live & settled).astype(int), held=live.astype(int), fast=overspeed.astype(int))


def run_lamps(agent, truth, tasks, tape, record=None):
    hits = np.zeros((len(agent.modes), len(tape)), int)
    for j, (switch, start, target) in enumerate(tasks.transpose(0, 2, 1)):
        state = np.broadcast_to(start, hits.shape)
        for k in range(2):
            t = 2*j+k
            reverse = tape[:, t]
            command, p = agent.act(state, (target, 2-k), setting=switch,
                                   oracle=reverse if 'oracle' in agent.modes else None)
            actual = command ^ reverse
            after = truth[switch, state, actual]
            symbol = agent.observe(after)
            if record is not None:
                record(t, state, command, p, actual, after, symbol, switch, target)
            state = after
        hits += state == target
    return dict(hits=hits)


def evaluate(checkpoint, truth, switches, seed, pattern, n, modes=model.MODES, gap=1):
    brain = model.Controller(checkpoint)
    rng = stream(seed, 71)
    kick = rng.uniform(.2, .55, (n, 2))*rng.choice([-1, 1], size=(n, 2))
    noise = stream(seed, 73).normal(size=(n, 261, 4))*SENSOR
    goals = puzzles(truth, switches, stream(seed, 75), n)
    rig_tape = wiring(stream(seed, 72), pattern, n, 260, gap)
    lamp_tape = wiring(stream(seed, 74), pattern, n, 64, gap)
    rig_score = run_rig(brain.start('rig', (n,), modes), noise, rig_tape, kick)
    lamp_score = run_lamps(brain.start('lamps', (n,), modes), truth, goals, lamp_tape)
    return {'rig': rig_score, 'lamps': lamp_score}
