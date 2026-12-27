"""Existing hidden-change experiments. Physical FP and labels stay here."""
import json
import numpy as np
import av_world
import av_camera
import gravity_check
import identify_check
from pend_discover import LENGTHS, step
from trio_arm import NOMINAL
from link_spectrum_run import panel, train, observe
from link_changes import Bank, Adaptive, REGIMES


def calibrate():
    panels, probes = [], []
    for cause, level in REGIMES:
        x = NOMINAL.copy()
        if cause == 3:
            x[1:] *= level/100
        elif cause == 4:
            x[0] = level/100
        panels.append(panel(np.zeros(0,dtype='i8'), np.zeros((1,4),dtype='i8'),x,
                            9.81*(level/100 if cause==1 else 1),
                            level/100 if cause==2 else 1)[0])
        z = np.zeros((7,4))
        readings = []
        for t in range(12):
            u = np.arange(7)/4 if not t else np.zeros(7)
            z = step(x,LENGTHS,z,u*(level/100 if cause==2 else 1),
                     9.81*(level/100 if cause==1 else 1))
            if t in (5,11):
                readings.append(observe(z)[:,:2])
        probes.append(np.column_stack(readings))
    return Bank(panels, np.stack(probes))


def evaluate(book, bank, study, adaptive):
    s = study.schedule
    n = len(s.hit)
    rng = np.random.default_rng([study.seed,421])
    agent = Adaptive(book,bank,n,adaptive)
    z = s.initial.copy()
    params = np.tile(NOMINAL,(n,1))
    log = np.zeros((701,n,10))
    causes = np.zeros((701,n),int)
    last, reason = np.zeros(n,int),np.zeros(n,int)
    u = np.zeros(n)
    for t in range(701):
        live = reason == 0
        if not live.any():
            break
        hit = s.hit == t
        if t:
            active = np.where((s.change<=t)&(t<s.back),study.truth,0)
            params[:,0] = np.where(active==4,study.value,NOMINAL[0])
            params[:,1:] = NOMINAL[1:]*np.where(active==3,study.value,1.)[:,None]
            torque = u*np.where(active==2,study.value,1.)
            gravity = 9.81*np.where(active==1,study.value,1.)
            disturbed = study.disturbance==t
            if disturbed.any():
                ix = disturbed
                z[ix] = identify_check.strike(z[ix],s.site[ix],study.impulse[ix],params[ix,0])
            if hit.any():
                z[hit] = av_world.strike(z[hit],s.site[hit],s.force[hit])
            z = step(params,LENGTHS,z,torque,gravity)
            z[~live]=0.
            _, fail = gravity_check.judge(z,t)
            last[live], reason[live] = t, fail[live]
        jitter = rng.normal(size=(n//3 if study.disturbance[0]>=0 else n,2))*.0003
        if len(jitter)!=n:
            jitter = np.tile(jitter,(3,1))
        rgb = av_camera.frame(np.column_stack([z[:,0],z[:,0]+z[:,1]])+jitter)
        sound = np.zeros_like(s.sound)
        sound[hit]=s.sound[hit]
        action, label = agent.act(rgb, sound)
        causes[t] = label[:,0]
        log[t,:,:4], log[t,:,6], log[t,:,7], log[t,:,8] = z, causes[t], u, np.where(label[:,0] == 4, label[:,1]/(100*NOMINAL[0]), label[:,1]/100)
        u = action / 4
        u[reason!=0] = 0
    result = identify_check.measure(study,log,causes,last,reason)
    return {int(k):dict(trials=int((study.truth==k).sum()),
                        balanced=int(((reason==0)&(study.truth==k)).sum()),
                        strict=int(result['passed'][study.truth==k].sum()),
                        early=int(result['early'][study.truth==k].sum()),
                        majority_correct=int(((result['diagnosis']==k)&(study.truth==k)).sum()))
            for k in np.unique(study.truth)}


def run():
    book, _ = train()
    bank = calibrate()
    bank.tap = bank.first  # replay the original comparison, including the weak probe
    report = dict(bank=bank.audit)
    for task,study in [('gravity',identify_check.previous('reverse')),
                       ('identify',identify_check.fresh())]:
        for adaptive in (False,True):
            report[task+('_adaptive' if adaptive else '_fixed')] = evaluate(book,bank,study,adaptive)
    learned = bank.tap
    for task,study in [('gravity',identify_check.previous('reverse')),
                       ('identify',identify_check.fresh())]:
        for tap in (0,6):
            bank.tap = tap
            report[task+'_adaptive_tap_'+str(tap)] = evaluate(book,bank,study,True)
    bank.tap = learned
    return report


def robustness():
    # Exploratory comparison on different noise and event schedules. The
    # family and magnitude distributions are those of the existing benches.
    book, _ = train()
    bank = calibrate()
    result = dict(bank=bank.audit)
    reverse = identify_check.previous('reverse')
    reverse.seed = 85394052
    reverse.schedule = gravity_check.setup(len(reverse.truth), reverse.seed)
    for task, study in [('gravity', reverse),
                        ('identify', identify_check.fresh(seed=87511422))]:
        for name, tap in [('first',bank.first), ('margin',bank.robust)]:
            bank.tap = tap
            result[task+'_'+name] = evaluate(book, bank, study, True)
    return result


if __name__=='__main__':
    import sys
    print(json.dumps(robustness() if '--margin' in sys.argv else run(), indent=2))
