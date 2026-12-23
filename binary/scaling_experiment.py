"""060. First swings on new geometries from a learned scaling relation."""
from study_suite import ROOT, Suite
from study_runner import main


class ScalingSuite(Suite):
    def settings(self, study, profile):
        cfg = super().settings(study, profile)
        # Fixture slots, independent families and physical target counts differ.
        cfg.update(machines=16, families_per_block=1, sources_per_family=17, targets_per_family=8)
        return cfg


SUITE = ScalingSuite(
    modules={'060': 'scaling_control'},
    reference=ROOT/'scaling-results'/'cpu.json',
    seed_offset=80,
    sources=('scaling_experiment.py', 'scaling_control.py', 'scaling_fit.py', 'scaling_data.py',
             'scaling_audit.py', 'living_control.py', 'living_brake.py', 'living_fit.py',
             'free_fit.py', 'free_plan.py', 'free_control.py', 'pend_discover.py',
             'study_suite.py', 'study_review.py', 'study_runner.py'),
)


if __name__ == '__main__':
    main(SUITE)
