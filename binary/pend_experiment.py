"""045–053, pendulum studies with progressively less supplied mechanics."""

from study_suite import ROOT, Suite
from study_runner import main


SUITE = Suite(
    modules={f'{i:03d}': 'pend_gravity' if i == 52 else 'pend_'+group
             for first, group in ((45, 'adapt'), (48, 'swing'), (51, 'discover'))
             for i in range(first, first+3)},
    reference=ROOT/'pend-results'/'cpu.json',
    seed_offset=30,
    sources=('pend_experiment.py', 'pend_adapt.py', 'pend_swing.py', 'pend_paths.json',
             'pend_discover.py', 'pend_gravity.py', 'study_suite.py', 'study_runner.py', 'study_review.py'),
)


def references():
    return {s: SUITE.truth(s) for s in SUITE.studies}


if __name__ == '__main__':
    main(SUITE)
