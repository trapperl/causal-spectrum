"""Model fitting uses anonymous readings on clean histories. No need-to-query labels."""
import argparse
from pathlib import Path

from evidence_policy import learn
from evidence_world import panel, paid
from evidence_experience import fit_actions
from recovery_model import codes
from logic_rules import save
from recovery_train import checkpoint
from sense_memory import remember
from sense_world import make, SEEDS

DEFAULT = Path('runs/evidence')


def train(out):
    out.mkdir(parents=True,exist_ok=True)
    for seed in SEEDS:
        model = checkpoint(seed)
        def examples(split, key):
            events,f,_ = make(seed,split)
            memory = remember(model,events)
            future = paid(seed,f,key)
            return (memory,future[:,:,0]),(codes(model,memory),panel(seed,f,key),future)
        train_readings,train_trials = examples('train',11)
        val_readings,val_trials = examples('fresh',12)
        policy = learn(model,*train_readings,*val_readings)
        policy['empirical'] = fit_actions(train_trials,val_trials)
        save(out/f'{seed}.json',policy)
        print(seed,'hits',policy['hits'],'misses',policy['misses'],
              'ask after 0 to 4 confirmations',policy['actions'][0][:5])


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--out',type=Path,default=DEFAULT)
    train(p.parse_args().out)
