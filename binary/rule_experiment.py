"""067. Replace example search with a compact additive transition program."""
from study_runner import main
from study_suite import ROOT, Suite


SUITE = Suite(
    modules={'067': 'rule_control'},
    reference=ROOT/'rule-results'/'cpu.json',
    seed_offset=99,
    sources=('rule_experiment.py', 'rule_control.py', 'rule_memory.py', 'rule_audit.py',
             'rule_cost.py', 'rollout_memory.py', 'rollout_control.py', 'rollout_audit.py',
             'rollout_experiment.py', 'travel_memory.py', 'travel_control.py',
             'direct_control.py', 'direct_memory.py', 'carry_hidden.py', 'carry_cost.py',
             'pend_discover.py', 'free_control.py', 'glide_scene.py', 'glide_experiment.py',
             'study_suite.py', 'study_review.py', 'study_runner.py'),
)


if __name__ == '__main__':
    main(SUITE)
