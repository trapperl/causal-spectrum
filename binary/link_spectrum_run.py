"""External real project rig, renderer, exercise selection and judge."""
import json
import numpy as np
import bridge_rig
import av_check
import av_camera
import av_world
import link_spectrum as core

S = core.TICK/(2*np.pi)
UNITS = np.array([S,S,.02*S,.02*S])


def observe(states):
    return np.rint(states*UNITS).astype('i8')


def bench(words):
    z = np.zeros((len(words),4))
    z[:,0] = np.pi
    records = [observe(z)]
    for u in words.T:
        z = bridge_rig.plant(z, u/4)
        records.append(observe(z))
    return np.stack(records, axis=1)


def panel(words, path, params=None, gravity=9.81, power=1):
    from pend_discover import step, LENGTHS
    from trio_arm import NOMINAL
    if params is None:
        params = NOMINAL
    x = np.column_stack((np.vstack([path[:-1], np.zeros(4, dtype='i8')]), np.r_[words,0]))
    kicks = (np.eye(5,dtype='i8')[:,None]*np.array([-1,1])[None,:,None]*core.OFFSETS).reshape(10,5)
    starts = x[:,None]+kicks
    # Calibrate with admissible commands only. For a saturated center, move
    # the pair of input probes together, preserving the spacing.
    starts[:,8:,4] = np.clip(x[:,4], -12, 12)[:,None] + np.array([-8,8])
    states = starts[:,:,:4]/UNITS
    after = step(params, LENGTHS, states, power*starts[:,:,4]/4, gravity)
    return observe(after)


def camera():
    labels = np.column_stack([np.arange(512), np.arange(512)*39%512])*2048
    return core.View(av_camera.frame(labels/S), labels)


def ear():
    import link_spectrum_ear
    n = 4096
    r = np.random.default_rng(39154)
    z = r.uniform(-1.,1.,(n,4))*[.075,.075,.25,.25]
    u = r.uniform(-1.,1.,n)
    site, side = r.integers(2,size=n), r.choice([-1,1],n)
    strength = r.random(n)
    struck = av_world.strike(z,site,av_world.impulse(site,side,strength))
    quiet, hit = [observe(bridge_rig.plant(x,u))[:,:2] for x in (z,struck)]
    sounds = np.concatenate([av_world.knock(r,site,side,strength), av_world.noise(r,n)])
    return link_spectrum_ear.fit(sounds,np.vstack([hit-quiet,np.zeros_like(hit)]))


def play(book, mode='stereo', gap=20, n=32, seed=1312, commands=None):
    z, site, sign, strength, start, impact, ear_rng, video, _ = av_check.setup(n, seed)
    pulse = av_world.knock(ear_rng,site,sign,strength)
    force = av_world.impulse(site,sign,strength) if mode not in ('quiet','decoy') else np.zeros(n)
    agent = core.Stream(*book, n)
    failure = np.zeros(n,int)
    last = np.zeros(n,int)
    peak = np.zeros(n)
    for t in range(av_check.END+1):
        live = failure==0
        if not live.any():
            break
        if t:
            struck = av_world.strike(z, site, force*(impact==t))
            z[live] = bridge_rig.plant(struck[live], u[live]/4)
            angle, fail = av_check.judge(z,t)
            failure[live], last[live] = fail[live], t
            peak = np.maximum(peak, angle)
        see = ~((start<=t)&(t<start+gap)) & live
        jitter = video.normal(size=(n,2))*.0003
        rgb = av_camera.frame(np.column_stack([z[:,0],z[:,0]+z[:,1]])[see]+jitter[see]) if see.any() else None
        sound = av_world.noise(ear_rng,n)
        if mode!='quiet':
            sound[impact==t] = pulse[impact==t]
        if mode=='muted':
            sound.fill(0)
        elif mode=='swapped':
            sound = sound[:,::-1]
        u = agent.act(rgb,see,sound)
        if commands is not None:
            commands.append(np.where(failure==0,u,99))
    return dict(held=int(np.count_nonzero(failure==0)),reached_blackout=int((last>=start).sum()),
                starts=n, median_peak_millirad=int(np.median(peak)*1000),
                failures=np.bincount(failure,minlength=4)[1:].tolist())


def train():
    commands, losses = core.swing(bench)
    path = bench(commands[None])[0]
    policy = core.Policy(commands, path, panel(commands, path))
    return (policy, camera(), ear()), losses


def run():
    book, costs = train()
    tests = {(m+'_'+str(gap)):play(book, m, gap, n=256, seed=84271601)
             for m,gap in [('stereo',20),('muted',20),('decoy',20),('stereo',0),
                           ('muted',0),('stereo',30),('swapped',20)]}
    return dict(seed=84271601, swing_commands=book[0].words[:-1].tolist(),
                search_costs=costs, response_quotient=book[0].audit, ear=book[2].audit(),
                control=tests)


if __name__ == '__main__':
    print(json.dumps(run(), indent=2, sort_keys=True))
