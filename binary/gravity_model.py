"""Estimate a changing pose force from a stream of camera frames and commands."""
import numpy as np

import av_camera
import av_model as av
import bridge_rig
from free_plan import T, DT, error
import gravity_control as control


class Tracker:
    """Generalized least squares on short histories of angular displacements."""
    def __init__(self, rig, count, width=9):
        self.rig = rig
        self.width = width
        self.scale = np.ones(count)
        # Each tick contributes the two absolute-link displacements due
        # to field, motor, drag and unexplained motion, respectively.
        self.history = np.zeros((count, width, 4, 2))
        d = np.diff(np.eye(width+2), n=2, axis=0)
        # Angular acceleration uses second differences of noisy positions.
        # With independent camera errors D D^T is the leading covariance.
        # A small diagonal allowance covers other prediction errors.
        self.precision = np.linalg.inv(d@d.T + .003*np.eye(width))
        self.streak = np.zeros(count, int)
        self.previous = self.last = None
        self.se = np.full(count, np.inf)
        self.raw = np.ones(count)
        self.count = np.zeros(count, int)
        self.outlier = np.zeros(count, bool)
        self.cause = np.zeros(count, int)
        self.evidence = np.zeros((count, 3))

    def observe(self, pose, command):
        if self.previous is not None:
            state = np.column_stack([self.last, av.wrap(self.last-self.previous)/DT])
            predicted = bridge_rig.predict(self.rig, state, command)
            # Three competing explanations from the same learned law.
            # Subtract the unpowered response to isolate torque. Reversing
            # velocity separates odd drag from the even inertial terms.
            pose_only = state.copy()
            pose_only[:, 2:] = 0.
            reverse = state.copy()
            reverse[:, 2:] *= -1.
            a, b, c = bridge_rig.predict(self.rig, np.stack((pose_only, state, reverse)), 0.)
            field = av.absolute(a-pose_only)
            motor = av.absolute(predicted-b)
            drag = DT*.5*(b[:, 2:]-c[:, 2:])-DT*state[:, 2:]
            drag[:, 1] += drag[:, 0]
            delta = av.absolute(av.wrap(pose-predicted[:, :2]))
            x = np.stack((field, motor, drag), axis=1)
            self.history[:, :-1] = self.history[:, 1:]
            self.history[:, -1, :3] = x
            self.history[:, -1, 3] = delta
            # A short impulse can masquerade as a different field in a pooled
            # fit. Exclude a window if gravity alone cannot fit a single tick.
            local = (field*delta).sum(1)/np.maximum((field*field).sum(1), 1.e-20)
            residual = delta-field*np.clip(local, -2.65, .65)[:, None]
            self.outlier = abs(residual).max(axis=1) > .0045
            self.count = np.where(self.outlier, 0, self.count+1)
            self.update()
        self.previous, self.last = self.last, pose

    def update(self):
        x = self.history[:, :, :3].transpose(0, 2, 1, 3)
        delta = self.history[:, None, :, 3]
        weight = self.precision@x
        info = np.maximum((weight*x).sum((2, 3)), 1.e-20)
        dot = (weight*delta).sum((2, 3))
        offset = np.clip(dot/info, [-2.65, -1., -1.], [.65, 1., 2.])
        # Drop in weighted squared prediction error for each fitted explanation.
        self.evidence = (2*dot-info*offset)*offset/.00045**2
        self.raw = 1+dot[:, 0]/info[:, 0]
        self.se = .00045/np.sqrt(info[:, 0])
        ready = self.count >= self.width
        significant = self.evidence.max(axis=1) > 25.
        self.cause = np.where(significant, self.evidence.argmax(axis=1)+1, 0)
        candidate = 1+offset[:, 0]
        shift = candidate-self.scale
        plausible = (self.cause == 1) | ((self.scale != 1.) & (self.cause == 0))
        change = (ready & plausible & (abs(shift) > .18+4*self.se)
                  & (abs(candidate) > .28))
        direction = np.sign(shift).astype(int)
        repeated = direction == np.sign(self.streak)
        self.streak = np.where(change, direction+repeated*self.streak, 0)
        adopt = abs(self.streak) >= 2
        self.scale[adopt] = candidate[adopt]
        refine = ready & plausible & ~adopt & (self.se < .18) & (self.scale != 1.) & (abs(shift) < .42)
        self.scale[refine] += .18*shift[refine]
        # Preserve the original calibration as an exact recall target.
        self.scale[abs(self.scale-1) < .14] = 1.


def grid(wish):
    requested = np.floor(np.clip(wish, -5., 5.)*8192+.5)
    return np.floor((requested+1023)/2048)/4.


class Batch:
    """Independent controllers batched across rows, one visible frame per tick."""
    def __init__(self, model, count, probe=1.5, adaptive=True):
        self.model = model
        self.rig = model['rig']
        self.feedback = control.Feedback(self.rig)
        self.tracker = Tracker(self.rig, count)
        self.adaptive = adaptive
        self.scale = np.ones(count)
        self.tick = 0
        self.u = np.zeros(count)
        self.probe = probe

    def act(self, frames, audio=None):
        pose = av.joints(av_camera.observe(self.model['camera'], frames))
        return self.decide(pose, audio)

    def decide(self, pose, audio=None):
        t = self.tick
        if self.adaptive:
            self.tracker.observe(pose, self.u)
            self.scale = self.tracker.scale
        if t == 0:
            self.estimate = np.column_stack((pose, np.zeros_like(pose)))
        else:
            self.estimate = control.predict(self.rig, self.estimate, self.u, self.scale)
            if audio is not None:
                change = av.features(audio) @ self.model['ear']['weights']
                self.estimate += np.column_stack((DT*change, change))
            innovation = av.wrap(pose-self.estimate[:, :2])
            beta = np.where(abs(innovation).max(axis=1)>.003, .88, .25)
            self.estimate[:, :2] += .82*innovation
            self.estimate[:, 2:] += (beta/DT)[:, None]*innovation
        if t < T:
            self.u = av.command(self.model, self.estimate, t)
        else:
            desired = (self.feedback(self.scale)*error(self.estimate)).sum(axis=1)
            # One 20 ms tap every 240 ms, independent of the test schedule.
            tap = self.probe*(-1)**(t//12) if t%12==0 else 0.
            self.u = grid(desired+tap)
        self.tick += 1
        return self.u
