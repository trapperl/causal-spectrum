"""128. World-paired comparisons with separate decisions for each contribution."""
import numpy as np

import assess126
import hybrid128 as h


METRICS = ('links', 'both', 'motion', 'path', 'endpoint', 'goals', 'forecast', 'replay', 'exact_map')
BINARY = ('both', 'path', 'goals', 'forecast', 'replay', 'exact_map')
PROOF = ('known_links', 'new_links', 'masks', 'unique_mask', 'free', 'log2_maps', 'certified_map')
# Each entry asks whether the hybrid improves over the named control.
PRIMARY = ('large', 'small', 'geometry')
TARGET = 'hybrid'


def _combine(rows, arms, keys, n):
    for row in rows:
        if set(row) != set(arms) or any(set(m) != set(keys) for m in row.values()):
            raise ValueError('Missing or extra measurements')
    result = assess126.reduce(rows)
    for row in result.values():
        for v in row.values():
            if v.shape != (n,) or not np.isfinite(v).all() or (v < 0).any():
                raise ValueError('Invalid per-world data')
    return result


def summarize(rows, n):
    if n < 2 or not rows:
        raise ValueError('Insufficient evidence')
    metrics = _combine([m for m, _ in rows], h.INPUTS, METRICS, n)
    proof = _combine([p for _, p in rows], ('prior', *h.QUESTIONS), PROOF, n)
    for name, row in metrics.items():
        if any((v > 1).any() for v in row.values()) or any(
                not np.isin(row[k], [0, 1]).all() for k in BINARY):
            raise ValueError('Invalid scores')
        if name not in (*h.MODELS, 'same_raw') and not row['replay'].all():
            raise ValueError('Constrained replay failed')
    for row in proof.values():
        if ((row['known_links'] > 288).any() or (row['masks'] < 1).any()
                or (row['masks'] > 26).any() or (row['free'] > 144).any()
                or not np.array_equal(row['new_links']+proof['prior']['known_links'],
                                      row['known_links'])):
            raise ValueError('Invalid certificate counts')
    differences = {arm: {k: assess126.paired(metrics[TARGET][k].astype(float)-row[k])
                         for k in METRICS} for arm, row in metrics.items() if arm != TARGET}
    counts = {arm: {k: int(row[k].sum()) for k in BINARY} for arm, row in metrics.items()}
    return dict(worlds=n, means=assess126.means(metrics), counts=counts,
                certificates=assess126.means(proof), paired=differences)


def decision(results):
    if set(results) != set(h.FINAL) or any(
            row['worlds'] != h.BATCHES*h.BATCH for row in results.values()):
        raise ValueError('Missing test worlds')
    def beats(controls, metric='motion'):
        return all(row['paired'][arm][metric]['supported']
                   for row in results.values() for arm in controls)
    return dict(passed=beats(PRIMARY), primary_controls=list(PRIMARY),
                motion={name: {arm: v['motion']['supported'] for arm, v in row['paired'].items()}
                        for name, row in results.items()},
                paths_over_primary=beats(PRIMARY, 'path'),
                learned_placement=beats(['count_large']),
                learned_completion=beats(['same_neighbors']),
                designed_over_menu=beats(['menu_canonical']),
                canonical_over_direct=beats(['same_projected']),
                large_over_small_same_panel=beats(['same_small']),
                large_over_transformer_same_panel=beats(['same_transformer']))
