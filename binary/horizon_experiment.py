"""068–069. Single-snapshot rules on short and extended action plans."""
from study_runner import main
from study_suite import ROOT, Suite


class HorizonSuite(Suite):
    def settings(self, study, profile):
        cfg = super().settings(study, profile)
        # Keep the same number of scored time points and save all raw predictions.
        if study == '069':
            cfg['machines'] = 32
        return cfg


SUITE = HorizonSuite(
    modules={'068': 'horizon_control', '069': 'horizon_control'},
    reference=ROOT/'horizon-results'/'cpu.json',
    seed_offset=99,
    sources=('horizon_experiment.py', 'horizon_control.py', 'horizon_audit.py',
             'horizon_cost.py', 'horizon_replay.py', 'horizon_analysis.py', 'rule_memory.py',
             'rollout_memory.py', 'rollout_control.py', 'rollout_audit.py',
             'rollout_experiment.py', 'travel_memory.py', 'travel_control.py',
             'direct_control.py', 'direct_memory.py', 'carry_hidden.py', 'carry_cost.py',
             'pend_discover.py', 'free_control.py', 'glide_scene.py', 'glide_experiment.py',
             'study_suite.py', 'study_review.py', 'study_runner.py'),
)


if __name__ == '__main__':
    main(SUITE)
