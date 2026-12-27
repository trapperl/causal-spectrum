"""Original Bridge fixtures and quantized instruments. FP stays on this side."""
from pathlib import Path
import json
import numpy as np

import bridge_rig
import bridge_sessions as fixture
import link_spectrum
from link_spectrum_run import observe, bench, panel as reset_panel
import link_transfer as core
import world_experiment

SEED = 933401
N = 64
MODES = ('shared', 'local', 'equal_local', 'shuffled', 'unpooled', 'one_step',
         'no_memory', 'peer_only')


def practice(kind, policy, panel, truth, switches, seed, pattern, part):
    """Same practice distribution as bridge_sessions.practice, new adapters."""
    key = 10*part + (0 if kind == 'rig' else 3)
    n = fixture.NTRAIN
    tape = fixture.wiring(fixture.stream(seed, key), pattern, 1, n)[0]
    rng = fixture.stream(seed, key+1)
    if kind == 'lamps':
        setting = rng.choice(np.setdiff1d(np.arange(16), switches), n)
        start = rng.integers(16, size=n)
        command = rng.integers(4, size=n)
        after = truth[setting, start, command ^ tape]
        return core.panel_evidence(start, command, after, setting, panel)
    noise = rng.normal(size=(2, n, 4))*fixture.SENSOR
    start = rng.uniform(-1., 1., (n, 4))*[.12, .12, .8, .8]
    command = rng.integers(1, 21, n)*rng.choice([-1, 1], n)
    after = bridge_rig.plant(start, command*(1-2*tape)/4) + noise[1]
    return core.rig_evidence(observe(start+noise[0]), command, observe(after),
                             link_spectrum.HORIZON, policy)


class Adapter:
    """Translate only the rig's visible instrument values and command units."""
    modes = MODES

    def __init__(self, policy, panel, rates, n):
        self.policy, self.panel, self.rates = policy, panel, rates
        self.history = np.full((len(MODES), n), core.SIZE-1, dtype=np.int64)
        self.changes = []

    def act(self, before, goal, setting=None, oracle=None):
        if oracle is not None:
            raise ValueError("hidden labels are forbidden")
        p = np.take_along_axis(self.rates, self.history, axis=1)
        self.setting = setting
        self.goal = goal
        if setting is None:
            self.before = observe(before).reshape(-1, 4)
            wanted = self.policy.command(self.before, goal).reshape(p.shape)
            self.command = core.rig_command(wanted, p)
            same = core.rig_command(wanted[:1], self.rates[:, self.history[0]])
        else:
            self.before = before
            target, remaining = goal
            choose = core.panel_command
            self.command = choose(self.panel, before, setting, target, remaining, p)
            same = choose(self.panel, before[:1], setting, target, remaining,
                          self.rates[:, self.history[0]])
        self.changes.append(same[1:] != same[0])
        return (self.command / 4 if setting is None else self.command), p

    def observe(self, after):
        if self.setting is None:
            y = core.rig_evidence(self.before, self.command.ravel(),
                                  observe(after).reshape(-1, 4), self.goal, self.policy)
            y = y.reshape(self.history.shape)
        else:
            y = core.panel_evidence(self.before, self.command, after, self.setting, self.panel)
        self.history = core.next_states(self.history, y)
        return y


def world(policy, index):
    seed = SEED + index
    data = world_experiment.draw(seed, 1)
    x = data['train']
    panel, blocks = core.clean_panel(x[0], np.take_along_axis(data['truth'], x, axis=2)[0])
    truth = data['truth'][0].T.reshape(16, 16, 4)
    switches = data['reserved'][0, ::16]//16
    shape = {'rig': index, 'lamps': (index+1) % 4}
    logs = {kind: [practice(kind, policy, panel, truth, switches, seed, pattern, p)
                   for p in (1, 2, 3, 4)] for kind, pattern in shape.items()}
    shared = core.Memory(logs['rig'][:2] + logs['lamps'][:2])
    out = dict(learned_panel_blocks=blocks,
               held_out_lamp_errors=int((panel[switches] != truth[switches]).sum()),
               table=shared.table.audit())
    for kind, other in [('rig', 'lamps'), ('lamps', 'rig')]:
        local = logs[kind][:2]
        shuffled = [fixture.stream(seed, 91+j).permutation(log)
                    for j, log in enumerate(logs[other][:2])]
        rates = np.stack([shared.rates(), core.Memory(local).rates(),
                          core.Memory(logs[kind]).rates(), core.Memory(local + shuffled).rates(),
                          shared.rates(pool=False), shared.rates(limit=1),
                          np.zeros(core.SIZE, dtype=np.int64), core.Memory(logs[other][:2]).rates()])
        agent = Adapter(policy, panel, rates, N)
        # Target pattern appeared on the other machine only.
        if kind == 'rig':
            rng = fixture.stream(seed, 71)
            kick = rng.uniform(.2, .55, (N, 2))*rng.choice([-1, 1], size=(N, 2))
            noise = fixture.stream(seed, 73).normal(size=(N, 261, 4))*fixture.SENSOR
            tape = fixture.wiring(fixture.stream(seed, 72), shape[other], N, 260)
            # Restrict command comparisons to live steps of the shared arm.
            # The evaluator removes its own jitter only for scoring.
            alive = [np.ones(N, dtype=bool)]
            def score_live(t, before, command, p, actual, sensed, symbol):
                state = sensed[0] - noise[:, t+1]
                v, w = state[:, 2:].T
                valid = np.maximum.reduce([abs(v), abs(w), abs(v+w)]) <= 25
                if t >= 159:
                    valid &= fixture.tilt(state) <= .35
                alive.append(alive[-1] & valid)
            scores = fixture.run_rig(agent, noise, tape, kick, record=score_live)
            if not np.array_equal(alive[-1], scores['held'][0]):
                raise AssertionError('unequal live masks')
            valid = np.array(alive[:-1])
            clean = Adapter(policy, panel, rates, N)
            healthy = fixture.run_rig(clean, noise, np.zeros_like(tape), kick)
            out['rig_clean_without_memory'] = int(healthy['hits'][MODES.index('no_memory')].sum())
        else:
            goals = fixture.puzzles(truth, switches, fixture.stream(seed, 75), N)
            tape = fixture.wiring(fixture.stream(seed, 74), shape[other], N, 64)
            scores = fixture.run_lamps(agent, truth, goals, tape)
            valid = np.ones((64, N), dtype=bool)
        changed = np.sum(np.array(agent.changes) & valid[:, None, :], axis=(0, 2))
        out[kind] = dict(test_pattern=shape[other],
                         hits=dict(zip(MODES, scores['hits'].sum(axis=1).tolist())),
                         live_requests=int(valid.sum()),
                         requested_differences=dict(zip(MODES[1:], changed.tolist())))
    return out


def run():
    source = Path(__file__).resolve().parent.parent / 'results/spectrum/repair-links/report.json'
    words = np.array(json.loads(source.read_text())['swing_commands'], dtype=np.int64)
    path = bench(words[None])[0]
    policy = link_spectrum.Policy(words, path, reset_panel(words, path))
    worlds = [world(policy, i) for i in range(4)]
    total = {}
    for kind in ('rig', 'lamps'):
        total[kind] = {metric: {mode: sum(w[kind][metric][mode] for w in worlds)
                               for mode in worlds[0][kind][metric]}
                       for metric in ('hits', 'requested_differences')}
        total[kind]['live_requests'] = sum(w[kind]['live_requests'] for w in worlds)
    return dict(seed=SEED, sessions_per_pattern=N, total=total, worlds=worlds,
                rig_clean_without_memory=sum(w['rig_clean_without_memory'] for w in worlds))


if __name__ == '__main__':
    print(json.dumps(run(), indent=2))
