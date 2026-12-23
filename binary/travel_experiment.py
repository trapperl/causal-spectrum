"""065. Direct, action-conditioned prediction of signed angular displacement."""
from study_runner import main
from study_suite import ROOT, Suite


SUITE = Suite(
    modules={'065': 'travel_control'},
    reference=ROOT/'travel-results'/'cpu.json',
    seed_offset=99,
    sources=('travel_experiment.py', 'travel_control.py', 'travel_memory.py',
             'travel_audit.py', 'direct_control.py', 'direct_memory.py',
             'carry_hidden.py', 'carry_cost.py', 'pend_discover.py', 'free_control.py',
             'glide_scene.py', 'glide_experiment.py', 'study_suite.py',
             'study_review.py', 'study_runner.py'),
)


if __name__ == '__main__':
    main(SUITE)
