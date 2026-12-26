"""Recompute fresh outcomes and audit direction and magnitude beyond the pass rule."""
from argparse import ArgumentParser
import json
from pathlib import Path

import numpy as np

import identify_check as check
import identify_score as score


def describe(study, log, last):
    """Assess the final changed second. Payload is a response index, not a mass."""
    idx = np.arange(len(last))[:, None]
    window = log[study.schedule.back[:, None]-np.arange(1, 51), idx]
    setting, multiplier = window[:, :, 6], window[:, :, 8]
    adjustment = np.where(setting == study.truth[:, None], multiplier-1., 0.)
    estimate = np.median(adjustment, axis=1)
    actual = study.value-np.where(study.truth == 4, .45, 1.)
    complete = last >= study.schedule.back-1
    return dict(direction_ok=(complete & (np.sign(actual) == np.sign(estimate))).astype(int).tolist(),
                estimate=[float(round(v, 6)) if ok else None for v, ok in zip(estimate, complete)])


def audit(out):
    checkpoint, bank = score.load(out)
    study = check.fresh()
    audit = {}
    for mode in ('selected', 'fixed'):
        result = check.run(checkpoint, bank, study, mode)
        log, diagnoses, last, reasons = result
        saved = json.loads((out/'scores.json').read_bytes())['studies']['fresh']['rows'][mode]
        for field, values in check.measure(study, *result).items():
            np.testing.assert_array_equal(values, saved[field])
        audit[mode] = describe(study, log, last)
        print(mode, 'directions', sum(audit[mode]['direction_ok']), flush=True)
    score.save(out/'audit.json', audit)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=check.OUT)
    audit(parser.parse_args().out)
