"""066. Free-running, action-conditioned rollouts of a learned integer transition."""
from study_runner import main
from study_suite import ROOT, Suite


SUITE = Suite(
    modules={'066': 'rollout_control'},
    reference=ROOT/'rollout-results'/'cpu.json',
    seed_offset=99,
    sources=('rollout_experiment.py', 'rollout_control.py', 'rollout_memory.py',
             'rollout_audit.py', 'travel_memory.py', 'travel_control.py',
             'direct_control.py', 'direct_memory.py', 'carry_hidden.py', 'carry_cost.py',
             'pend_discover.py', 'free_control.py', 'glide_scene.py', 'glide_experiment.py',
             'study_suite.py', 'study_review.py', 'study_runner.py'),
)


if __name__ == '__main__':
    main(SUITE)
