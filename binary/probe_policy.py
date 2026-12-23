"""Learn anonymous operators. Find short experiments that split live hypotheses."""
from collections import deque

import numpy as np

from logic_rules import fit,predict


def train(samples):
    """See only one-step examples. Never train on words or fault labels."""
    bits = ((np.arange(8)[:,None] >> np.arange(3)) & 1).astype(np.uint8)
    operators = []
    for j in range(int(samples['action'].max())+1):
        subset = samples['action']==j
        x = bits[samples['before'][subset]]
        y = bits[samples['after'][subset]]
        rules = fit(x,y,width=3,mode='robust')
        predicted = predict(rules,bits)
        if (predicted<0).any():
            raise ValueError('One-step observations did not determine this action')
        operators.append((predicted @ np.array([1,2,4])).tolist())
    return operators


def opposites(table):
    """The two memories with the same three initial comparisons form a pair."""
    result = []
    for i,row in enumerate(table):
        other, = [j for j,col in enumerate(table) if i!=j and row[:3]==col[:3]]
        result.append(other)
    return result


class Planner:
    """The sensor table and single-action dynamics are learned. Fault models are supplied."""
    def __init__(self,operators,table):
        self.ops = np.asarray(operators).tolist()
        self.table = np.asarray(table).tolist()
        self.other = opposites(self.table)
        self.cache = {}

    def readings(self,x,y,gate):
        # 0 switched world, 1 opposite world with inverted output, 2 opposite
        # world with inverted sensor inputs. Actions occur before measurement.
        return self.table[x][gate],1-self.table[y][gate],self.table[self.other[y]][gate]

    def predict_word(self,start,gate,word):
        x,y = start,self.other[start]
        for j in word:
            x,y = self.ops[j][x],self.ops[j][y]
        return self.readings(x,y,gate)

    def design(self,start,gate,menu,live):
        """Search until the signature splits or the joint state graph closes."""
        key = start,gate,tuple(menu),tuple(live)
        if key in self.cache:
            return self.cache[key]
        initial = start,self.other[start]
        queue = deque([(initial,())])
        seen = {initial}
        while queue:
            (x,y),prefix = queue.popleft()
            bits = self.readings(x,y,gate)
            if len({bits[h] for h in live})>1:
                self.cache[key] = prefix,bits
                return prefix,bits
            for j in menu:
                nxt = self.ops[j][x],self.ops[j][y]
                if nxt not in seen:
                    seen.add(nxt)
                    queue.append((nxt,prefix+(j,)))
        self.cache[key] = None
        return None

    def investigate(self,start,gate,menu,hypotheses,read):
        """Choose before observing. A second experiment depends on the first outcome."""
        live = tuple(hypotheses)
        history = []
        while len(live)>1:
            plan = self.design(start,gate,menu,live)
            if plan is None:
                break
            word,predictions = plan
            if not word:
                raise ValueError('This benchmark requires an ambiguous starting reading')
            measured = tuple(read(word,len(history)))
            if len(measured)%2!=1 or any(b not in (0,1) for b in measured):
                raise ValueError('Expected an odd number of binary measurements')
            majority = int(sum(measured)*2>len(measured))
            live = tuple(h for h in live if predictions[h]==majority)
            history.append((word,measured))
        return (live[0] if len(live)==1 else -1),history,live
