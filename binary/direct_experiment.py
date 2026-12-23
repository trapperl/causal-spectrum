"""064. Direct action-conditioned motion prediction."""
from study_runner import main
from study_suite import ROOT, Suite


SUITE = Suite(
    modules={'064': 'direct_control'},
    reference=ROOT/'direct-results'/'cpu.json',
    seed_offset=99,
    sources=('direct_experiment.py', 'direct_control.py', 'direct_memory.py',
             'direct_audit.py', 'carry_hidden.py', 'carry_cost.py', 'pend_discover.py',
             'free_control.py', 'study_suite.py', 'study_review.py', 'study_runner.py'),
)


if __name__ == '__main__':
    main(SUITE)
