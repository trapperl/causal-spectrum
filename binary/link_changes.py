"""Integer tracking of a changing double pendulum from images and stereo.
Class membership is relative to the declared finite intervention panel.
"""
from collections import deque
import numpy as np
from effect_rows import EffectTable
from link_spectrum import K, Q, feedback, wrap

# Supplied candidate intervention regimes, in hundredths. Index zero is
# the calibration machine. No test identity or schedule is available.
REGIMES = ((0,100),(1,-100),(1,-60),(1,50),(2,60),(2,75),(2,140),
           (3,45),(3,60),(3,180),(3,220),(4,18),(4,24),(4,80),(4,100))


class Bank:
    def __init__(self, panels, probes):
        # For each candidate use the complete matched set of signed offsets.
        # Color the two rate responses jointly. No noisy-test counts here.
        table = EffectTable(range(10))
        for j, panel in enumerate(panels):
            for k, row in enumerate(panel.tolist()):
                table.add(j,k,tuple(row))
        table.freeze()
        reps = table.representatives()
        if len(reps) != len(panels):
            raise ValueError("some causes are indistinguishable on this panel")
        self.audit = dict(table.audit(), best_probe=table.distinguish(reps))
        # Ask the action that most separates candidate machines when
        # only the two delayed, coarsely observable joint readings survive.
        menu = tuple(range(probes.shape[1]))
        questions = EffectTable(menu)
        for j, responses in enumerate(probes):
            for a, measured in enumerate(responses):
                questions.add(j, a, tuple(((measured + 64)//128).tolist()))
        questions.freeze()
        self.tap, score = questions.distinguish(reps)
        if self.tap is None:
            self.tap = 0
        self.audit['active_probe'] = dict(questions.audit(), command=self.tap,
                                          ordered_pairs=score)
        # Follow-up after the cheapest separating probe proved fragile.
        # For a common bounded coordinate error e, two signatures cannot
        # coincide when their max-coordinate separation exceeds 2e.
        self.first = self.tap
        distances = [min(int(abs(probes[i,a]-probes[j,a]).max())
                         for i in reps for j in reps if i < j) for a in menu]
        self.robust = max(menu, key=lambda a: distances[a])
        self.audit['margin_probe'] = dict(command=self.robust, minimum_gaps=distances)
        self.tap = self.robust
        self.labels = np.array(REGIMES, dtype=np.int64)[list(reps)]
        models = []
        for j in reps:
            measured = np.array([table.row(j,k)[0][0] for k in table.actions],dtype=np.int64)
            models.append(feedback(measured[None],np.zeros((1,4),dtype=np.int64))[:2])
        self.maps = np.stack([m[0][0] for m in models])
        self.gains = np.stack([m[1][0] for m in models])


class Monitor:
    """Compare recent joint residuals under alternative intervention laws.

    The slow estimate accumulates disagreement over multiple temporal
    windows. The fast loop continues to control every frame.
    """
    def __init__(self, bank, n, adaptive):
        self.bank = bank
        self.active = np.zeros(n, dtype=np.int64)
        self.adaptive = adaptive
        self.pending = deque(maxlen=6)
        self.history = deque(maxlen=24)
        self.scores = np.zeros((n,len(bank.maps)),dtype=np.int64)
        self.last = None
        self.speed = None

    def update(self, angles, applied, pulse):
        if self.last is not None:
            speed = wrap(angles-self.last)
            if self.speed is not None:
                x = np.column_stack([self.last,self.speed,applied])
                calc = (x @ self.bank.maps[:,:,2:].transpose(1,0,2).reshape(5,-1)
                        +Q//2)//Q
                residual = (speed-pulse)[:,None,:] - calc.reshape(len(angles),-1,2)
                self.pending.append(residual.clip(-12000,12000))
                if len(self.pending)==6:
                    # Integrated errors diminish camera jitter. Hammering
                    # the same observation repeatedly gives no extra votes.
                    joint = sum(d*w for d,w in zip(self.pending,(1,2,3,3,2,1)))
                    scores = (joint*joint).sum(2)
                    if len(self.history)==self.history.maxlen:
                        self.scores -= self.history.popleft()
                    self.history.append(scores)
                    self.scores += scores
                    losses = self.scores.copy()
                    losses[:,0] = losses[:,0]*9//10
                    if self.adaptive and len(self.history)==self.history.maxlen:
                        self.active = losses.argmin(axis=1)
            self.speed = speed
        self.last = angles


class Adaptive:
    def __init__(self, book, bank, n, adaptive):
        self.policy, self.eye, self.ear = book
        self.slow = Monitor(bank,n,adaptive)
        self.bank = bank
        self.u = np.zeros(n,dtype=np.int64)
        self.pred = np.zeros((n,4),dtype=np.int64)
        self.t = 0

    def act(self, rgb, pcm):
        t, self.t = self.t, self.t+1
        angles = self.eye.observe(rgb)
        pulse = self.ear.predict(pcm)
        state = self.pred.copy()
        state[:,:2] += pulse
        state[:,2:] += pulse
        diff = wrap(angles-state[:,:2])
        state[:,:2] = angles
        if t:
            state[:,2:] += (np.where(abs(diff)>900,7,2)*diff+4)//8
        if t < 160:
            self.u = self.policy.command(state,t)
            self.pred = self.policy.forecast(state,self.u,t)
        else:
            self.slow.update(angles, self.u, pulse)
            active = self.slow.active
            gain = self.bank.gains[active,:4]
            effort = ((state*gain).sum(1)+K//2)//K
            tap = self.bank.tap*(1-2*((t//12)%2)) if t%12==0 else 0
            self.u = np.clip(effort+tap,-20,20)
            x = np.column_stack([state,self.u])
            self.pred = ((x[:,:,None]*self.bank.maps[active]).sum(1)+Q//2)//Q
        return self.u, self.bank.labels[self.slow.active]
