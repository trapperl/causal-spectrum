"""061–063. Transfer across families, infer a hidden body and choose probes."""
from study_runner import main
from study_suite import ROOT, Suite


class CarrySuite(Suite):
    def settings(self, study, profile):
        cfg = super().settings(study, profile)
        if study == '061':
            # The fixture has 16 slots. The independent unit is a set of four families.
            cfg.update(machines=16, donor_families=3, new_families=1,
                       sources_per_family=17, targets_per_block=8)
        else:
            cfg.update(machines=16 if profile == 'pilot' else 128,
                       training_bodies=4096, pulse_steps=48, target_pulses=4)
        return cfg


SUITE = CarrySuite(
    modules={'061': 'carry_transfer', '062': 'carry_hidden', '063': 'carry_active'},
    reference=ROOT/'carry-results'/'cpu.json',
    seed_offset=99,
    sources=('carry_experiment.py', 'carry_transfer.py', 'carry_hidden.py',
             'carry_active.py', 'carry_audit.py', 'scaling_control.py', 'scaling_data.py',
             'scaling_fit.py', 'living_control.py', 'living_brake.py', 'living_fit.py',
             'free_fit.py', 'free_plan.py', 'free_control.py', 'pend_discover.py',
             'study_suite.py', 'study_review.py', 'study_runner.py'),
)


if __name__ == '__main__':
    main(SUITE)
