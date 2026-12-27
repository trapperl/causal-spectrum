"""Replay paired sensor ablations on the stored trajectory, with a refitted ear."""
from pathlib import Path
import json
import numpy as np

from link_spectrum import Policy
from link_spectrum_run import camera, ear, bench, panel, play

HERE = Path(__file__).resolve().parent.parent/'results/spectrum/repair-links'


class OneQuestion:
    def __init__(self, trained):
        self.trained = trained

    def predict(self, pcm):
        return self.trained.predict(pcm, representative=True)


def run():
    record = json.loads((HERE/'report.json').read_text())
    u = np.array(record['swing_commands'], dtype=np.int64)
    history = bench(u[None])[0]
    policy = Policy(u, history, panel(u, history))
    eye, trained = camera(), ear()
    single = OneQuestion(trained)
    result = {}
    for gap in (20,30):
        logs = []
        for sensor in (trained,single):
            actions = []
            trial = play((policy,eye,sensor), gap=gap, n=256, seed=record['seed'], commands=actions)
            logs.append((trial, np.stack(actions)))
        if logs[0][0] != record['control']['stereo_'+str(gap)]:
            raise AssertionError('paired trial failed to replay')
        result[gap] = dict(all_equivalent=logs[0][0], one_representative=logs[1][0],
                           changed_live_commands=int(((logs[0][1] != logs[1][1]) &
                                                       (logs[0][1] != 99) & (logs[1][1] != 99)).sum()))
    return result


if __name__=='__main__':
    print(json.dumps(run(), indent=2))
