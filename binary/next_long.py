"""082. Replay a frozen sand rule at new grid strides and longer horizons."""
from math import isclose

import numpy as np

import lag_sand as world
import scale_sand as planner
import shared_run
import shared_sand as sand

# Fit boards, test boards per size and steps. The model is fitted once per study.
SIZES = {'smoke': (32, 3, 32), 'pilot': (64, 4, 48), 'full': (256, 12, 128)}
SIDES = (64, 128, 256)
FIT_SEED = 17800000
FIT_DIGEST = '7cd152de91dc982b2f1897eaa13974d3de0b5e5d7e6890770eb8cf730f23abf9'
FIT_ORDER = [128, 64, 192, 127, 256, 63, 129, 65, 193, 191]
WIDTH = 10
KEYS = 3**WIDTH


def _check(ok, field):
    if not ok:
        raise ValueError('Invalid long sand '+field)


def _slices(steps):
    return sorted({t for t in (1, 8, 32, 64, steps) if t <= steps})


def displacement(k, stride):
    """The harness translates a learned flat lag into a new flat lag with known stride."""
    if k == world.N:
        return None
    lag = k - world.N//2
    rows = (lag + planner.SIDE//2)//planner.SIDE
    return lag + rows*(stride-planner.SIDE)


def compile_rule(model, offsets):
    """Exhaust all ternary tuples, including unused command=2. No physics involved."""
    x = np.zeros((KEYS, world.N+1), np.uint8)
    keys = np.arange(KEYS, dtype=np.int32)
    for k in reversed(offsets):
        x[:, k] = keys % 3
        keys //= 3
    lut = model.predict(x)
    _check(lut.shape == (KEYS,) and lut.dtype == np.uint8 and lut.max() <= 2, 'rule')
    return lut


def _cpu(lut, shifts, initial, actions):
    frame = initial.reshape(len(initial), -1)
    path = np.empty((len(actions), *initial.shape), np.uint8)
    for t, command in enumerate(actions):
        key = np.zeros(frame.shape, np.int32)
        for lag in shifts:
            key *= 3
            key += command[:, None] if lag is None else np.roll(frame, -lag, axis=1)
        frame = lut[key]
        path[t] = frame.reshape(initial.shape)
    return path


def _cuda(lut, shifts, initial, actions):
    import torch
    table = torch.as_tensor(lut, device='cuda')
    frame = torch.as_tensor(initial, device='cuda').reshape(len(initial), -1)
    plans = torch.as_tensor(actions, device='cuda')
    path = torch.empty((len(actions), *frame.shape), dtype=torch.uint8, device='cuda')
    for t, command in enumerate(plans):
        key = torch.zeros_like(frame, dtype=torch.int32)
        for lag in shifts:
            key.mul_(3).add_(command[:, None] if lag is None else torch.roll(frame, -lag, 1))
        frame = table.index_select(0, key.ravel().long()).reshape_as(frame)
        path[t].copy_(frame)
    return path.reshape(len(actions), *initial.shape).cpu().numpy()


def _both(devices, lut, offsets, stride, initial, actions):
    shifts = [displacement(k, stride) for k in offsets]
    cpu, ns = shared_run.timed('cpu', _cpu, lut, shifts, initial, actions)
    times = dict(cpu=ns)
    if 'cuda' in devices:
        gpu, times['cuda'] = shared_run.timed('cuda', _cuda, lut, shifts, initial, actions)
        _check(np.array_equal(cpu, gpu), 'CPU/CUDA free forecast')
    cpu.setflags(write=False)
    return cpu, times


def _plans(seed, n, steps):
    # Complementary plans share no command at any time. Four-step blocks.
    first = np.random.default_rng([seed, 82002]).integers(2, size=(steps//4,n), dtype=np.uint8)
    return np.stack([first, 1-first], axis=2).reshape(-1, 2*n).repeat(4, axis=0)


def _moments(p, a, old_p, old_a, start):
    """One step. Keep the two branches of each starting board together."""
    n = len(start)//2
    def total(mask):
        return mask.reshape(n,-1).sum(1)
    hit = p == a
    moved = a != start
    apart = a[::2] != a[1::2]
    active = a != old_a
    called = p != old_p
    masses = (start == sand.GRAIN).sum((1,2))
    error = np.abs((p == sand.GRAIN).sum((1,2)) - masses)
    return np.stack([total(moved & hit), total(moved | (p != start)),
                     total(apart), total(hit & np.repeat(apart, 2, axis=0)),
                     total(active), total(called), total(active | called),
                     total(active & hit & (old_a == old_p)),
                     total(error)])


def _counts(path, truth, initial):
    old_p = old_a = initial
    slices = _slices(len(truth))
    acc = np.zeros((9, len(initial)//2), np.int64)
    out = {}
    for t, (p, a) in enumerate(zip(path, truth, strict=True), 1):
        values = _moments(p, a, old_p, old_a, initial)
        acc += values
        if t in slices:
            out[str(t)] = values.tolist()
        old_p, old_a = p, a
    out['all'] = acc.tolist()
    return out


def _metrics(records, masses, steps, side):
    out = {}
    for k, raw in records.items():
        t = steps if k == 'all' else 1
        limit = 2*t*side**2
        data = np.asarray(raw)
        _check(data.shape == (9,len(masses)) and data.dtype.kind in 'iu' and
               data.min() >= 0 and data.max() <= limit, 'counts')
        hit, union, apart, good, changed, called, motion, correct, err = data
        _check((union>0).all() and (hit<=union).all() and (2*apart<=limit).all()
               and (good<=2*apart).all() and (correct<=np.minimum(changed,called)).all()
               and (motion>=np.maximum(changed,called)).all() and
               (motion+correct<=changed+called).all(), 'change counts')
        divergent = apart > 0
        _check(k != 'all' or divergent.all(), 'empty plan comparison')
        out[k] = dict(change_iou=float((hit/union).mean()),
                      accuracy=float(1-(union-hit).mean()/limit),
                      divergent_accuracy=(float((good[divergent]/(2*apart[divergent])).mean())
                                          if divergent.any() else None),
                      divergent_boards=int(divergent.sum()),
                      relative_mass_error=float((err/(2*t*masses)).mean()),
                      active_fraction=float(changed.mean()/limit),
                      predicted_active_fraction=float(called.mean()/limit),
                      transition_iou=float(correct.sum()/motion.sum()) if motion.any() else None)
    return out


def _pairs(records):
    def scores(k):
        good, union = np.array(records[k]['all'][:2])
        return good/union
    out = {}
    for k in records:
        if k == 'mapped':
            continue
        d = scores('mapped')-scores(k)
        gain, se = float(d.mean()), float(d.std(ddof=1)/np.sqrt(len(d)))
        out[k] = dict(gain=gain, se=se, supported=gain>2*se, adverse=gain< -2*se)
    return out


def _decision(metrics, pairs, steps):
    final, overall = metrics['mapped'][str(steps)], metrics['mapped']['all']
    tests = dict(change=overall['change_iou'] >= .80, final=final['change_iou'] >= .75,
                 action=overall['divergent_accuracy'] >= .75,
                 mass=final['relative_mass_error'] <= .10,
                 controls=pairs['raw']['supported'] and pairs['copy']['supported'])
    return dict(**tests, passed=all(tests.values()))


def _sample(initial, actions, mapped, truth):
    # Save a fixed central crop in both branches. These are observed frames, no interpolation.
    first = (initial.shape[-1]-64)//2
    area = slice(first, first+64)
    ticks = _slices(len(actions))
    sample = dict(board=0, origin=[first,first], side=64, steps=ticks,
                  initial=sand._pack(initial[0,area,area]), plans=actions[:,:2].T.tolist())
    for label, path in [('mapped',mapped),('truth',truth)]:
        sample[label] = [[sand._pack(path[t-1,j,area,area]) for t in ticks] for j in (0,1)]
    return sample


def run(stage, seed, ex):
    train, n, steps = SIZES[stage]
    fit_seed = FIT_SEED if stage == 'full' else seed
    model, boards, offsets = planner._fit(fit_seed, train, ex)
    if stage == 'full':
        _check(ex.records['learned']['model']['sha256'] == FIT_DIGEST and
               list(offsets) == FIT_ORDER, '078 replay')
    lut = compile_rule(model, offsets)
    plans = _plans(seed, n, steps)
    data, pending = {}, {}
    for side in SIDES:
        states = sand.scenes(seed, 82001+side, n, side)
        _check(len(set(map(bytes, states))) == n and
               not set(map(bytes, states)).intersection(map(bytes, boards)), 'board overlap')
        initial = np.repeat(states, 2, axis=0)
        paths = {'copy': np.broadcast_to(initial, (steps,*initial.shape))}
        timings = {}
        for name, stride in [('mapped',side), ('raw',planner.SIDE)]:
            if name == 'raw' and side == planner.SIDE:
                continue
            paths[name], timings[name] = _both(ex.backend.devices, lut, offsets, stride, initial, plans)
        pending[side] = (initial, paths)
        data[str(side)] = dict(start_sha256=world._digest(states), rollout_ns=timings,
                               forecast_sha256={k:world._digest(p) for k,p in paths.items()})
    # All plans and sizes frozen and digested before running any test physics.
    for side in SIDES:
        initial, paths = pending[side]
        truth = world.reference(initial, plans)
        mass = (initial[::2] == sand.GRAIN).sum((1,2))
        _check((mass > 0).all() and np.array_equal(
            (truth == sand.GRAIN).sum((2,3)), np.broadcast_to(np.repeat(mass,2), truth.shape[:2])),
            'reference mass')
        counts = {k:_counts(p,truth,initial) for k,p in paths.items()}
        metrics = {k:_metrics(v,mass,steps,side) for k,v in counts.items()}
        pairs = _pairs(counts)
        data[str(side)].update(truth_sha256=world._digest(truth), masses=mass.tolist(),
                               counts=counts, metrics=metrics, paired=pairs)
        if side == SIDES[-1]:
            sample = _sample(initial, plans, paths['mapped'], truth)
    return dict(train=2*train*planner.SIDE**2, test=2*n*steps*sum(k*k for k in SIDES),
                test_boards=n, steps=steps, fit_seed=fit_seed, offsets=list(offsets),
                plans_sha256=world._digest(plans), train_sha256=world._digest(boards),
                rule_sha256=world._digest(lut), rule_bytes=lut.nbytes,
                rollout_cells=2*n*steps*(SIDES[0]**2+2*sum(k*k for k in SIDES[1:])),
                sizes=data, sample=sample,
                decision=_decision(metrics,pairs,steps) if stage=='full' else None)


def verify(stage, seed, result, models, selection):
    r = result
    train, n, steps = SIZES[stage]
    fit_seed = FIT_SEED if stage=='full' else seed
    _check(r['fit_seed']==fit_seed and r['steps']==steps and r['test_boards']==n and
           r['train']==2*train*planner.SIDE**2 and r['test']==2*n*steps*sum(k*k for k in SIDES)
           and r['rollout_cells']==2*n*steps*(SIDES[0]**2+2*sum(k*k for k in SIDES[1:])),
           'study dimensions')
    offsets = r['offsets']
    _check(len(set(offsets)) == len(offsets) == WIDTH and 0 <= min(offsets) <= max(offsets) <= world.N
           and selection == [dict(seed=fit_seed,rows=8192,candidates=257,selected=offsets)],
           'selected addresses')
    _check(models.keys()=={'learned'} and r['sizes'].keys()==set(map(str,SIDES)), 'study keys')
    m = models['learned']
    _check(m['score_rows']==r['rule_bytes']==KEYS and m['vote_entries']==3*KEYS
           and m['target_bytes']==[0,1,2] and m['input_columns']==sorted(offsets)
           and m['train']==r['train'], 'compilation')
    if stage=='full':
        _check(offsets==FIT_ORDER and m['model']['sha256']==FIT_DIGEST, '078 model')
    def match(a, b):
        if isinstance(b, dict):
            _check(a.keys()==b.keys(),'keys')
            for k,v in b.items():
                match(a[k],v)
        elif isinstance(b,float):
            _check(isclose(a,b,abs_tol=1e-12,rel_tol=0),'metric')
        else:
            _check(a==b,'count or decision')
    for side in SIDES:
        record = r['sizes'][str(side)]
        methods = {'mapped','copy'} if side == planner.SIDE else {'mapped','copy','raw'}
        _check(record['counts'].keys()==record['metrics'].keys()==record['forecast_sha256'].keys()==methods
               and record['rollout_ns'].keys()==methods-{'copy'}, 'methods')
        for times in record['rollout_ns'].values():
            _check(times.keys()==m['fit_ns'].keys() and min(times.values())>0, 'rollout times')
        masses = np.asarray(record['masses'])
        _check(masses.shape==(n,) and masses.dtype.kind in 'iu' and masses.min()>0
               and masses.max()<=side**2,'masses')
        counts = record['counts']
        keys = set(map(str,_slices(steps))) | {'all'}
        for name, rows in counts.items():
            _check(rows.keys()==keys,'horizons')
            for k, values in rows.items():
                _check(all(values[j]==counts['mapped'][k][j] for j in (2,4)), 'common truth')
                if name=='copy':
                    _check(all(not any(values[j]) for j in (0,5,7,8)), 'copy control')
            match(record['metrics'][name], _metrics(rows,masses,steps,side))
        match(record['paired'],_pairs(counts))
    expected = _decision(record['metrics'],record['paired'],steps) if stage=='full' else None
    match(r['decision'], expected)
    sample = r['sample']
    plans = _plans(seed,n,steps)
    _check(world._digest(plans)==r['plans_sha256'] and sample['board']==0 and
           sample['origin']==[(SIDES[-1]-64)//2]*2 and sample['side']==64 and
           sample['steps']==_slices(steps) and sample['plans']==plans[:,:2].T.tolist(), 'sample')
    planner._unpack(sample['initial'])
    for key in ('mapped','truth'):
        _check(len(sample[key])==2,'sample branches')
        for branch in sample[key]:
            _check(len(branch)==len(sample['steps']),'sample horizons')
            for frame in branch:
                planner._unpack(frame)
