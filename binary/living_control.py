"""059. One hanging start, four live attempts, and a hidden change of length."""
from base64 import b64encode
import numpy as np

from glide_experiment import _count
from glide_scene import stream
from free_control import speed, tilt, T, HOLD, FALL, SETTLE, DOWN, SENSOR, SPEED_LIMIT
import free_plan as planner
import pend_discover as plant
import living_fit as learner
import living_brake as brake


FIRST = 512
TOTAL = T+HOLD
GAP = brake.TICKS
BUDGET = FIRST+2*learner.STEPS+6*GAP+4*TOTAL
NAMES = ('first', 'second', 'third', 'fourth')
LAST = ('gated', 'frozen', 'always')
GROUPS = {'059': dict(
    settle=NAMES, entry=NAMES, balanced=NAMES, overspeed=NAMES, ready=NAMES,
    achieved=('by_second', 'first', 'by_fourth'),
    sequence=('down_up_again', 'during_and_after'),
    gain=('updated', 'first_plan'), switched=('before', 'during'),
    unchanged=('before', 'during'), detected=('innovation', 'silent'),
    prompt=('innovation', 'silent'), early=('innovation', 'silent'),
    false_alarm=('innovation', 'silent'), prior_alarm=('innovation', 'silent'),
    final=LAST, changed=LAST, same=LAST, longer=LAST, shorter=LAST,
    rescue=LAST, lost=LAST, forecast=('early', 'updated'), shifted=('refit', 'old'),
    plan_ok=('initial', 'revised', 'new_body'), fast_motion=('explore', 'brake', 'launch'))}


def comparisons(study):
    # Four attempts plus an early-policy fork on 2 and two possible policies on 4.
    # For the last attempt, selection between two already evaluated branches is causal.
    return (6*TOTAL*len(planner.TORQUES))//4


def alarm(laws, states, commands):
    """First cluster of unexpected changes in angular rates. No event clock or labels."""
    data = np.concatenate([states[:, :-1], commands[..., None]], axis=-1)
    observed = np.diff(states[..., 2:], axis=1)
    predicted = np.stack([law(x) for law, x in zip(laws, data)])*plant.DT
    unusual = np.max(abs(predicted-observed), axis=-1) > .045
    cum = np.pad(np.cumsum(unusual, axis=1), ((0, 0), (1, 0)))
    trigger = cum[:, 1:]-cum[:, np.maximum(np.arange(1, states.shape[1])-8, 0)] >= 4
    return np.where(trigger.any(1), trigger.argmax(1)+1, -1)


def identify(observed, command, seed, guard):
    laws, plans = [], []
    for z, u in zip(observed, command, strict=True):
        guard()
        law = learner.fit(z, u)
        laws.append(law)
        plans.append(planner.plan(law, seed, guard))
    return laws, plans


def forecast(laws, p, rods, inputs):
    """Independent query states are for evaluation only, after all actions are fixed."""
    expected = plant.step(p[:, None], rods[:, None], inputs[..., :4], inputs[..., 4])
    expected = (expected[..., 2:]-inputs[..., 2:4])/plant.DT
    pred = np.stack([law(z) for law, z in zip(laws, inputs)])
    return (((pred-expected)**2).mean(1) <= .10**2*(expected**2).mean(1)).all(1)


def score(x):
    angles = tilt(x)
    too_fast = speed(x) > SPEED_LIMIT
    entry = (~too_fast[:, :T+1].any(1)) & (angles[:, T] <= FALL)
    held = (~too_fast.any(1)) & (angles[:, T:].max(1) <= FALL)
    success = held & (angles[:, -50:].max(1) <= SETTLE)
    ready = (tilt(x[:, 0]-DOWN) < .03) & (speed(x[:, 0]) < .2)
    return dict(entry=entry, balanced=held, settle=success,
                overspeed=too_fast.any(1), ready=ready)


def attempt(start, plans, params, lengths, noise, rank, guard):
    """All counterfactual policies start at the same *current* physical state."""
    count, bodies = len(plans), len(start)
    bank = planner.stack([p for policy in plans for p in policy])
    x = np.empty((count, bodies, TOTAL+1, 4))
    act = np.empty((count, bodies, TOTAL))
    x[:, :, 0] = start
    braking = np.zeros((count, bodies), bool)
    for j in range(TOTAL):
        if j % 20 == 0:
            guard()
        now = x[:, :, j]
        seen = now+noise[:, j]
        u = planner.choose(bank, seen.reshape(-1, 4), j, rank).reshape(count, bodies)
        # Switch to damping on excessive speed or a missed balance window.
        # Neither a fall nor a missed handoff freezes the plant.
        braking |= (speed(seen) > SPEED_LIMIT) | ((j >= T) & (tilt(seen) > FALL))
        act[:, :, j] = np.where(braking, brake.choose(seen, j+1), u)
        x[:, :, j+1] = plant.step(params, lengths[:, j], now, act[:, :, j])
    return x, act


class Stream:
    """State is written once per transition. Adjacent phases share their boundary."""
    def __init__(self, params, old, new, switch, base, guard):
        self.m, self.guard, self.t = len(params), guard, 0
        self.p = params
        self.phases = []
        self.states = np.empty((self.m, BUDGET+1, 4))
        self.states[:, 0] = DOWN
        self.acts = np.empty((self.m, BUDGET))
        self.rods = np.where(np.arange(BUDGET+1)[None, :, None] >= switch[:, None, None],
                             new[:, None], old[:, None])
        self.noise = stream(base, 59001).normal(size=self.states.shape)*SENSOR/20.
        self.feedback = stream(base, 59002).normal(size=self.states.shape)*SENSOR

    def record(self, phase, width, rate, number=None, result=None):
        self.phases.append((phase, self.t, self.t+width, rate, number, result))
        self.t += width

    def samples(self, begin):
        span = slice(begin, self.t+1)
        return self.states[:, span]+self.noise[:, span], self.acts[:, begin:self.t].copy()

    def roll(self, width, raw=None, label='Brake'):
        for j in range(width):
            if j % 100 == 0:
                self.guard()
            k = self.t+j
            x = self.states[:, k]
            if raw is not None:
                cmd = learner.command(raw[:, j], x+self.noise[:, k])
            else:
                cmd = brake.choose(x+self.feedback[:, k], j)
            self.acts[:, k] = cmd
            self.states[:, k+1] = plant.step(self.p, self.rods[:, k], x, cmd)
        self.record(label, width, 6 if raw is not None else 8)
        return speed(self.states[:, self.t-width:self.t+1]).max(1) > SPEED_LIMIT

    def launch(self, number, plans, rank, selected=None):
        start = self.t
        span = slice(start, start+TOTAL)
        paths, controls = attempt(self.states[:, start], plans, self.p, self.rods[:, span],
                                  self.feedback[:, span], rank, self.guard)
        if selected is None:
            selected = np.zeros(self.m, int)
        # The selected policy is fixed before the first command of the attempt.
        idx = (selected, np.arange(self.m))
        path, act = paths[idx], controls[idx]
        np.testing.assert_array_equal(path[:, 0], self.states[:, start])
        self.states[:, start+1:start+TOTAL+1] = path[:, 1:]
        self.acts[:, span] = act
        metrics = score(path)
        self.record('Swing up', T, 1, number)
        self.record('Hold', HOLD, 1, number, metrics['settle'])
        return metrics, [score(p)['settle'] for p in paths]


def execute(base, m, rank, guard):
    if m < 4 or m % 4:
        raise ValueError('Need balanced quartets')
    p = plant.draw(base, m)
    old = np.tile(plant.LENGTHS, (m, 1))
    rng = stream(base, 59003)
    kind = rng.permutation(m) % 4
    changed = kind < 2
    shift = np.where(kind == 0, -1., np.where(kind == 1, 1., 0.))
    new = old*(1+shift[:, None]*rng.uniform(.15, .30, (m, 2)))
    when = rng.integers(25, 116, m)
    third_start = FIRST+learner.STEPS+4*GAP+2*TOTAL
    switch = np.where(changed, third_start+when, BUDGET+1)
    rig = Stream(p, old, new, switch, base, guard)
    seed = int(stream(base, 59004).integers(2**31))
    fast, coast, outcomes = [], [], []

    def explore(width, tag, label):
        rng = stream(base, tag)
        prompts = np.stack([learner.excite(int(rng.integers(2**31)), width) for _ in range(m)])
        fast.append(rig.roll(width, prompts, label))

    def launch(number, plans, selected=None):
        coast.append(rig.roll(GAP))
        metrics, alternate = rig.launch(number, plans, rank, selected)
        outcomes.append(metrics)
        return alternate

    explore(FIRST, 59005, 'Explore')
    early, first = identify(*rig.samples(0), seed, guard)
    launch(1, [first])
    coast.append(rig.roll(GAP))
    explore(learner.STEPS, 59006, 'Explore further')
    # The revision includes the entire first failed or successful attempt.
    revised, second = identify(*rig.samples(0), seed, guard)
    revised_hit, unmodified_hit = launch(2, [second, first])
    prior_alarm = alarm(revised, *rig.samples(rig.t-TOTAL))
    launch(3, [second])
    assert rig.t-TOTAL == third_start
    detected_at = alarm(revised, *rig.samples(third_start))
    use_new = detected_at >= 0

    # All bodies get the same diagnostic window. No simulator event flag, time of
    # change or physical parameter is available to the fit or policy selector.
    coast.append(rig.roll(GAP))
    start = rig.t
    explore(learner.STEPS, 59007, 'Probe again')
    recent, last = identify(*rig.samples(start), seed, guard)
    stale, updated = launch(4, [second, last], use_new.astype(int))
    assert rig.t == BUDGET
    if not np.isfinite(rig.states).all() or not np.isin(rig.acts, planner.TORQUES).all():
        raise ValueError('Non-finite state or invalid motor command')

    # Reconstruct all true transitions, including every handoff, before scoring.
    nxt = plant.step(p[:, None], rig.rods[:, :-1], rig.states[:, :-1], rig.acts)
    np.testing.assert_allclose(nxt, rig.states[:, 1:], rtol=0., atol=1.e-10)
    query = stream(base, 59008).uniform(-1., 1., (m, 128, 5))*[np.pi, np.pi, 10., 10., 5.]
    final = np.stack([outcomes[-1]['settle'], stale, updated])
    before, during = outcomes[1]['settle'], outcomes[2]['settle']
    correct = detected_at > when
    first_hit = outcomes[0]['settle']
    last_hit = outcomes[3]['settle']
    rows = dict(achieved=[first_hit | before, first_hit, first_hit | before | during | last_hit],
                sequence=[(before & ~during & last_hit)[changed], (before & during & last_hit)[changed]],
                gain=[revised_hit, unmodified_hit],
                switched=[before[changed], during[changed]],
                unchanged=[before[~changed], during[~changed]],
                final=final, changed=final[:, changed], same=final[:, ~changed],
                longer=final[:, kind == 1], shorter=final[:, kind == 0],
                rescue=final & ~stale, lost=~final & stale,
                forecast=[forecast(a, p, old, query) for a in (early, revised)],
                shifted=[forecast(a, p, new, query)[changed] for a in (recent, revised)],
                plan_ok=[[row['feasible'] for row in bank] for bank in (first, second, last)],
                fast_motion=[np.any(fast, axis=0), np.any(coast, axis=0),
                             np.any([row['overspeed'] for row in outcomes], axis=0)])
    for key in ('entry', 'balanced', 'settle', 'ready', 'overspeed'):
        rows[key] = [o[key] for o in outcomes]
    for key, bits in dict(detected=correct[changed],
                          prompt=(correct & (detected_at <= when+12))[changed],
                          early=(use_new & ~correct)[changed],
                          false_alarm=use_new[~changed], prior_alarm=prior_alarm >= 0).items():
        rows[key] = [bits, np.zeros_like(bits)]
    # Prospective film subject. First altered body by index, regardless of success.
    i = int(np.flatnonzero(changed)[0])
    totals = {k: {policy: _count(value) for policy, value in zip(GROUPS['059'][k], vals, strict=True)}
              for k, vals in rows.items()}
    model = dict(study='059', base=base, system=i, seed=seed, ticks=BUDGET,
                 equations=[bank[i].export() for bank in (early, revised, recent)],
                 tape=recording(rig, i, switch[i], detected_at[i], third_start))
    return totals, model, rig, switch, detected_at


def recording(rig, i, change, detected, third_start):
    """Store actual poses and quantized commands, with no re-simulation needed."""
    xy = rig.states[i, :, :2]
    pair = np.rint(np.arctan2(np.sin(xy), np.cos(xy))*10000).astype('<i2')
    cmd = np.rint(rig.acts[i]*4).astype('i1')
    stages = [dict(phase=title, start=a, end=b, speed=rate, attempt=num,
                   outcome=None if result is None else 'Settled' if result[i] else 'Missed')
              for title, a, b, rate, num, result in rig.phases]
    return dict(dt=plant.DT, old=rig.rods[i, 0].tolist(), new=rig.rods[i, -1].tolist(),
                mass=float(rig.p[i, 0]), change=int(change),
                alarm=None if detected < 0 else int(third_start+detected),
                phases=stages, angles=b64encode(pair.tobytes()).decode(),
                motor=b64encode(cmd.tobytes()).decode())


def run(study, base, n, rank, guard, trace=None):
    if study != '059' or type(n) is not int or n % 16 or n < 16:
        raise ValueError('Expected study 059 with complete blocks of four attempts per body')
    totals, model, rig, switch, alarm_step = execute(base, n//4, rank, guard)
    if trace is not None:
        trace.update(switch=switch.tolist(), alarm=alarm_step.tolist(),
                     settle=[row[-1].tolist() for row in rig.phases if row[-1] is not None],
                     elapsed=rig.t*plant.DT)
    return totals, model
