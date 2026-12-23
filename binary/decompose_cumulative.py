"""Exploratory follow-up to 025. Disable pairs after fitting, on the entire panel.

The primary experiment disabled pairing on the mixtures. Here we extend that
control to the whole panel and ask which part of the learning curve changes.
No new gains are fitted across worlds and no observations are added.
"""
import json
import numpy as np

import cumulative_experiment as ex
import cumulative_memory as memory
import cumulative_scene as scene
import record_cumulative as replay
import scientist_model as sm


def hits(bank, exam, pairs):
    trials, readings, (design, truth) = exam
    result = []
    for k in (1, 2):
        curve, _ = memory.predict(bank, trials[:k], readings[:28, :k], pairs=pairs)
        prediction = np.einsum('ntj,nj->nt', design[:28], curve)
        result.append(abs(prediction-truth[:28]) <= .025)
    return np.stack(result).sum(axis=(0, 2))


def angle(bank, target):
    """Best single function, up to scale and sign, within the reachable range."""
    z = np.linspace(0., 30/32, 1025)
    ref = scene._waves(z) @ target
    q = z*z

    def agreement(op):
        y = z*(1-q)*np.polynomial.polynomial.polyval(q, op['coef'])/(1+q*op['denom'])
        return abs(y @ ref)/(np.linalg.norm(y)*np.linalg.norm(ref))
    return float(max(map(agreement, bank.values())))


def analyze(base, trace, scores):
    exam = ex._exam(base)
    shapes = scene._shapes(base)
    bank, curves, align = {}, [], {}
    for j in range(9):
        for event in trace['events'][32*max(0, j-1):32*j]:
            if event['removed']:
                del bank[event['removed']]
            if event['op']:
                bank[event['id']] = event['op']
        if j in (0, 2, 4):
            ops = tuple(map(sm.evaluate, bank.values()))
            live = hits(ops, exam, True)
            single = hits(ops, exam, False)
            if (live.sum() != scores[f'panel{j}/live'] or
                    live[16:].sum() != scores[f'mix{j}/live'] or
                    single[16:].sum() != scores[f'composition{j}/singles']):
                raise ValueError('Reconstructed curve disagrees with experiment')
            curves.append(dict(live=int(live.sum()), no_pairs=int(single.sum()),
                               pure=int(live[:16].sum()), mixtures=int(live[16:].sum())))
        if j in (4, 7, 8):
            align['A'+str(j)] = angle(bank, shapes[0])
        if j in (4, 5):
            align['changed'+str(j)] = angle(bank, shapes[4])
    return dict(base=base, counts=curves, best_absolute_cosine=align)


def stats(x):
    return dict(mean=round(float(np.mean(x)), 8),
                se=round(float(np.std(x, ddof=1)/np.sqrt(len(x))), 8),
                positive=int(np.sum(x > 0)))


def summarize(rows):
    if len(rows) != 16 or len({row['base'] for row in rows}) != 16:
        raise ValueError('Need sixteen distinct sequences')
    denominators = dict(live=28*128, no_pairs=28*128, pure=16*128, mixtures=12*128)
    curves, second = {}, {}
    weights = np.array([1, -2, 1])
    for key, size in denominators.items():
        counts = np.asarray([[x[key] for x in row['counts']] for row in rows])
        if counts.shape != (16, 3) or (counts < 0).any() or (counts > size).any():
            raise ValueError('Invalid count')
        second[key] = (counts @ weights)/size
        curves[key] = dict(rates=np.round(counts.mean(axis=0)/size, 8).tolist(),
                           second_difference=stats(second[key]))
    np.testing.assert_allclose(second['live'], (16*second['pure']+12*second['mixtures'])/28,
                               atol=1e-12)
    alignment = {key: stats(np.asarray([row['best_absolute_cosine'][key] for row in rows]))
                 for key in rows[0]['best_absolute_cosine']}
    for item in alignment.values():
        del item['positive']
    return dict(checkpoints=[0, 64, 128], denominators=denominators, curves=curves,
                second_difference_due_to_pairing=stats(second['live']-second['no_pairs']),
                mean_best_absolute_cosine=alignment, blocks=rows)


def main():
    data, model, count, n, base = replay.read()
    rows = []
    for i in range(count):
        trace = {}
        record, _ = ex.block('025', base+i*100, n, trace=trace)
        replay.compare(data, model, i, record)
        scores = dict(zip(data['score_columns'], data['block_scores'][i]))
        rows.append(analyze(record['base'], trace, scores))
    print(json.dumps(summarize(rows), indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
