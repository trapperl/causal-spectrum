"""One SQLite-backed run. Restart Python between opportunities by default."""
import argparse
from pathlib import Path
import subprocess
import sys

from .memory_policy import Predictor, choose
from .memory_store import Memory
from .memory_train import BUDGET
from .memory_world import load


def request(db, sensor, reading, remaining, predictor, reveal):
    """Select all IDs before the first reading. Only requested records can be returned."""
    n = db.last_round()
    balance = BUDGET - len(db.log())
    selection = choose(db.pending(),sensor,reading,remaining,balance,predictor)
    attempts = [dict(id=identity,score=p,observation=reveal(identity))
                for identity,p in selection]
    db.apply(n+1,sensor,attempts)
    return len(attempts)


def step(folder,path):
    schedule = load(folder/'offers.json')
    predictor = Predictor.load(folder/'memory-full.json')
    with Memory(path) as db:
        n = db.last_round()
        if n>=6:
            return
        offer_id = schedule['example'][n]
        offer = schedule['offers'][offer_id]
        sensor = offer['sensor']
        remaining = 2 - sum(schedule['offers'][t]['sensor']==sensor
                            for t in schedule['example'][:n])
        # Delay opening the simulated sensor until the first chosen request.
        bank = None
        def reveal(identity):
            nonlocal bank
            if bank is None:
                bank = load(folder/'observations.json')
            return bank[identity][sensor][offer_id%3]
        amount = request(db,sensor,offer['reading'],remaining,predictor,reveal)
        print('Round',n+1,'sensor',sensor,'requested',amount,'open',len(db.pending()),flush=True)


def restart(folder,path):
    if not path.exists():
        with Memory(path) as db:
            db.seed(load(folder/'queue.json'))
    with Memory(path) as db:
        first = db.last_round()
    for _ in range(first,6):
        subprocess.run([sys.executable,'-m','jepa.memory_play','--out',str(folder),
                        '--db',str(path),'--step'],check=True)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--out',type=Path,default=Path('runs/memory'))
    parser.add_argument('--db',type=Path)
    parser.add_argument('--step',action='store_true',help='Run one opportunity on an initialized store')
    args=parser.parse_args()
    path=args.db or args.out/'memory.sqlite'
    if args.step:
        if not path.exists():
            raise FileNotFoundError('Initialize the queue with the default command')
        step(args.out,path)
    else:
        restart(args.out,path)


if __name__=='__main__':
    main()
