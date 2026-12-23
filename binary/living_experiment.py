"""059. Continuous system identification, swing-up and recovery."""
from study_suite import ROOT, Suite
from study_runner import main


class ContinuousSuite(Suite):
    def settings(self, study, profile):
        cfg = super().settings(study, profile)
        # Four bodies with four consecutive attempts each, no independent resets.
        cfg['machines'] = 16
        return cfg


SUITE = ContinuousSuite(
    modules={'059': 'living_control'},
    reference=ROOT/'living-results'/'cpu.json',
    seed_offset=80,
    sources=('living_experiment.py', 'living_control.py', 'living_fit.py', 'living_brake.py',
             'living_record.py', 'living_film.py', 'living_avi.py', 'free_fit.py', 'free_plan.py',
             'free_control.py', 'pend_discover.py', 'study_suite.py', 'study_review.py',
             'study_runner.py'),
)


def references():
    return {s: SUITE.truth(s) for s in SUITE.studies}


if __name__ == '__main__':
    main(SUITE)
