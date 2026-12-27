"""External apparatus for the two-link task. All simulation, calibrated
unit conversions, sensor rendering and the judge are separate from inference.
"""
import json
import numpy as np
import link_spectrum_run as lab
import link_spectrum as core
import bridge_rig
from link_direct import Atlas, Controller, Survey
import link_direct_eye


def station(states, menu):
    z = states[:,None,:]/lab.UNITS
    return lab.observe(bridge_rig.plant(z,menu[None,:]/4))[:,:,2:]


def eye():
    return link_direct_eye.fit_stream(lambda ticks: lab.av_camera.frame(ticks/lab.S))


def measure(words, path):
    import link_direct_score as score
    starts, legal = score.panel(words, path)
    moved = bridge_rig.plant(starts/lab.UNITS, legal/4)
    return np.rint(moved*lab.UNITS*score.SCALE).astype('i8')


def build(words, path):
    from link_direct_score import Score
    book = Score(words, path, measure(words, path))
    ref = np.vstack([path[:-1], np.zeros(4,dtype=np.int64)])
    return Controller(book, Atlas(station,ref))


# Keep the original unmodified evaluator (hidden state, calibrated video, stereo,
# site, push, failure and reach criteria). Only the command interface changes.
ORIGINAL = 84271601
ADDITIONAL = 29830011


class Ablation:
    def __init__(self, trained, mode, words):
        self.trained, self.mode = trained, mode
        self.words = np.r_[words, 0]

    def command(self, state, t):
        if self.mode == 'no_feedback':
            return np.full(len(state), self.words[min(t, core.HORIZON)], dtype=np.int64)
        return self.trained.command(state, t)

    def forecast(self, state, command, t):
        if self.mode == 'no_motor_history':
            command = np.zeros_like(command)
        return self.trained.forecast(state, command, t)


def _run(job):
    # On Linux, fork after calibration to share the read-only tables.
    name, mode, gap, seed = job
    book, words, low, sparse = _frozen
    controller, camera, ears = book
    if name in ('no_motor_history', 'no_feedback'):
        controller = Ablation(controller, name, words)
    if name == 'small_camera':
        camera = link_direct_eye.fit_stream(lambda ticks: lab.av_camera.frame(ticks/lab.S), n=512)
    if name.startswith(('midpoint_', 'combined_')):
        camera = low
    if name.startswith(('sparse_', 'combined_')):
        controller = sparse
    commands = []
    result = lab.play((controller,camera,ears), mode, gap, 256, seed, commands)
    result.update(gap_frames=gap, seed=seed, mode=mode)
    return name, result, np.stack(commands)


def evaluate(book, words, low, sparse, workers=1):
    global _frozen
    _frozen = book, words, low, sparse
    jobs = [(mode+'_'+str(gap), mode, gap, ORIGINAL)
            for mode, gap in [('stereo',20), ('muted',20), ('swapped',20),
                              ('decoy',20), ('stereo',0), ('muted',0),
                              ('stereo',30)]]
    jobs.extend((name,'stereo',20,ORIGINAL) for name in
                ('no_feedback', 'no_motor_history', 'small_camera'))
    jobs += [('additional_20','stereo',20,ADDITIONAL),
             ('additional_30','stereo',30,ADDITIONAL)]
    jobs.extend((model+'_'+str(gap), 'stereo', gap, ORIGINAL)
                for model in ('midpoint','sparse','combined') for gap in (20,30))
    jobs.extend(('combined_new_'+str(gap),'stereo',gap,ADDITIONAL) for gap in (20,30))
    try:
        if workers == 1:
            batches = list(map(_run, jobs))
        else:
            import multiprocessing
            with multiprocessing.get_context('fork').Pool(workers) as pool:
                batches = pool.map(_run, jobs)
    finally:
        _frozen = None
    references = {(r['seed'],r['gap_frames']):log for name,r,log in batches
                  if name in ('stereo_20','stereo_30','additional_20','additional_30')}
    out = {}
    for key, report, commands in batches:
        reference = references.get((report['seed'],report['gap_frames']))
        if reference is not None:
            k = min(len(reference), len(commands))
            alive = (commands[:k] != 99) & (reference[:k] != 99)
            changed = alive & (commands[:k] != reference[:k])
            report.update(paired_live=int(alive.sum()), changed_commands=int(changed.sum()))
        out[key] = report
    return out


def deviations(atlas, seed=8112):
    # Freeze first. Vary all four coordinates together and test every command,
    # including a new combination at every point of the actual swing.
    rng = np.random.default_rng(seed)
    n = 64
    total = samples = peak = both = 0
    for t, ref in enumerate(atlas.ref):
        x = ref+rng.integers(-2048,2049,(n,4))*[8,8,1,1]
        truth = station(x, core.MENU)
        d = abs(atlas.predict(x,t)[:,:,2:]-truth)
        total += int(d.sum())
        peak = max(peak, int(d.max()))
        samples += len(x)*len(core.MENU)
        both += int(np.all(d==0,axis=2).sum())
    return dict(seed=seed, trials=samples, exact_joint=both,
                absolute_tick_error=total, coordinates=2*samples, max_error=peak)


def validate_survey(full, sparse, survey):
    # All comparisons are made after fitting. Never feed a withheld command
    # to the sparse model. Undo the lossless row compression in each memory.
    exact = peak = total = 0
    for i, shared in enumerate(survey.profiles):
        for j, borrowed in enumerate(shared):
            def decode(table):
                values = table.book[i][table.edges[i,j]]
                return values + table.drift[i,j,:,None,:]
            errors = abs(decode(full) - decode(sparse))
            if borrowed:
                if errors[::full.bins//4].any() or errors[:,20].any():
                    raise AssertionError('a direct measurement was changed')
                keep = np.ones(len(errors), dtype=bool)
                keep[::full.bins//4] = False
                errors = errors[keep][:,core.MENU!=0]
                peak = max(peak, int(errors.max()))
                exact += int(np.all(errors == 0,axis=2).sum())
                total += errors.shape[0]*errors.shape[1]
            elif errors.any():
                raise AssertionError('measured row not preserved')
    if total+survey.cost != full.count:
        raise AssertionError('bad survey accounting')
    return dict(survey.audit(), withheld=total, exact=exact, max_error=peak)


def run(workers=1):
    commands, costs = core.swing(lab.bench)
    path = lab.bench(commands[None])[0]
    # Run the reduced acquisition first, before gathering withheld responses.
    from link_direct_score import Score
    measured = measure(commands, path)
    score = Score(commands, path, measured)
    scheme = Survey(station)
    low = link_direct_eye.synthesized(lambda ticks: lab.av_camera.frame(ticks/lab.S))
    sparse = Controller(score, Atlas(scheme,score.ref))
    controller = Controller(score, Atlas(station,score.ref))
    check = validate_survey(controller.atlas, sparse.atlas, scheme)
    camera, ears = eye(), lab.ear()
    scores = evaluate((controller,camera,ears),commands,low,sparse,workers)
    bounded = Score(commands,path,measured,bounded=True)
    comparison = dict(bounded=bounded.audit, seed=83921)
    for name, version in [('restricted',bounded), ('relaxed',score)]:
        trial = Controller(version,controller.atlas)
        comparison[name] = lab.play((trial,camera,ears), 'stereo',20,32,83921)
    return dict(controls=scores, swing=commands.tolist(), costs=costs,
                search_transitions=core.HORIZON*(56*1536+(len(costs)-56)*1025),
                forecast=controller.atlas.audit(), checks=deviations(controller.atlas),
                score=controller.score.audit, camera=camera.audit(), ear=ears.audit(),
                midpoint=low.audit(), survey=check, bounded_comparison=comparison,
                predicted_memory=sparse.atlas.audit(), sparse_checks=deviations(sparse.atlas))


if __name__ == '__main__':
    import argparse
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--workers', type=int, choices=range(1, 5), default=1)
    args = p.parse_args()
    print(json.dumps(run(args.workers), indent=2, sort_keys=True))
