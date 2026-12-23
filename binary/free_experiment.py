"""054–058. Discover equations, test them and plan a swing with no demonstration."""
from study_suite import ROOT, Suite
from study_runner import main


class Experiment(Suite):
    def settings(self, study, profile):
        cfg = super().settings(study, profile)
        # Four independently disturbed trials on each body share a costly plan.
        cfg['machines'] = 16 if profile == 'pilot' or study in ('057', '058') else 64
        return cfg


SUITE = Experiment(
    modules={'054': 'free_laws', '055': 'free_laws', '056': 'free_fit',
             '057': 'free_control', '058': 'free_control'},
    reference=ROOT/'free-results'/'cpu.json',
    seed_offset=50,
    sources=('free_experiment.py', 'free_laws.py', 'free_fit.py', 'free_control.py',
             'free_plan.py', 'pend_discover.py', 'study_suite.py', 'study_review.py', 'study_runner.py'),
)


def references():
    return {s: SUITE.truth(s) for s in SUITE.studies}


if __name__ == '__main__':
    main(SUITE)
