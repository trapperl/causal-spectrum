"""Use the same tiled FP32 vocabulary read for streaming, export and replay."""
import numpy as np

from ..qwen177.engine import Model as BaseModel, block, _norm
from ..qwen177.structure import EMBED, FINAL, READ
from ..qwen178.layout import Padded as BasePadded

# At hidden width 5,120 the converted weight tile costs at most 40 MiB.
# The 512-site score tile costs 4 MiB. The full logits stay on the host.
TILE = 2048


def readout(normalized, weight):
    """Return FP32 logits [sites, vocabulary] in batch-major order.

    Cast each BF16 weight tile before multiplication. Converting the result
    of a BF16 product would preserve its rounding and lose the distinction.
    """
    if (normalized.ndim < 2 or weight.ndim != 2 or min(normalized.shape) <= 0
            or not len(weight) or normalized.shape[-1] != weight.shape[1]):
        raise ValueError("invalid vocabulary geometry")
    width = weight.shape[1]
    if isinstance(normalized, np.ndarray):
        x = normalized.reshape(-1, width).astype(np.float32, copy=False)
        scores = np.empty((len(x), len(weight)), dtype=np.float32)
        for start in range(0, len(weight), TILE):
            w = weight[start:start+TILE].astype(np.float32, copy=False)
            scores[:, start:start+TILE] = x @ w.T
    else:
        import torch
        if normalized.device != weight.device:
            raise ValueError("readout device mismatch")
        device = normalized.device.type
        with torch.inference_mode(), torch.autocast(device, enabled=False):
            x = normalized.reshape(-1, width).float()
            scores = np.empty((len(x), len(weight)), dtype=np.float32)
            # The runner disables TF32 at startup. Honor this contract even
            # for local inference outside the runner, restoring caller state.
            restore = device == "cuda" and torch.backends.cuda.matmul.allow_tf32
            if restore:
                torch.backends.cuda.matmul.allow_tf32 = False
            try:
                for start in range(0, len(weight), TILE):
                    w = weight[start:start+TILE].float()
                    scores[:, start:start+TILE] = (x @ w.T).cpu().numpy()
                    del w
            finally:
                if restore:
                    torch.backends.cuda.matmul.allow_tf32 = True
    if not np.isfinite(scores).all():
        raise FloatingPointError("nonfinite FP32 vocabulary read")
    return scores


def _embed(emb, ids):
    if not isinstance(emb, np.ndarray):
        import torch
        ids = torch.as_tensor(ids, dtype=torch.long, device=emb.device)
    if ids.ndim != 2 or min(ids.shape) == 0:
        raise ValueError("bad batch geometry")
    return emb[ids]


class Model(BaseModel):
    """Reuse the BF16 decoder, physical slices and compact file format."""

    def forecasts(self, batches, first=-1, count=1, observe=None, *, auxiliary=None, observe_read=None):
        """Observe only the first scored layout and an optional independent tape.

        Run the auxiliary block first at each layer so its callback can hand
        its features to discovery immediately. It has no vocabulary read.
        """
        if not batches or count < 1:
            raise ValueError("empty forecast")
        if auxiliary is not None:
            aux_ids, callback = auxiliary
            if not callable(callback):
                raise ValueError("missing auxiliary observer")
        for key, w in self.parts():
            self.check()
            if key == "embed":
                states = [_embed(w[EMBED], ids) for ids in batches]
                if auxiliary is not None:
                    aux_state = _embed(w[EMBED], aux_ids)
            elif key == "read":
                if auxiliary is not None:
                    del aux_state
                if len(w[READ]) != self.plan.config["vocab_size"]:
                    raise ValueError("wrong vocabulary size")
                for x in states:
                    start = first if first >= 0 else x.shape[1] + first
                    if start < 0 or start + count > x.shape[1]:
                        raise ValueError("forecast outside history")
                    y = _norm(x[:, start:start+count], w[FINAL],
                              self.plan.config["rms_norm_eps"], self.plan.mass)
                    if observe_read is not None:
                        observe_read(y, w[READ])
                    yield readout(y, w[READ])
                    del y
            else:
                if auxiliary is not None:
                    aux_state = block(self.plan, int(key), w, aux_state, callback)
                for j in range(len(states)):
                    states[j] = block(self.plan, int(key), w, states[j],
                                      observe if j == 0 else None)
            del w
            self.check()


class Padded(BasePadded, Model):
    """Use 178's transient expansion with 180's FP32 forecast method."""


def execute(compact, mode):
    if not isinstance(compact, Model):
        raise ValueError("expected a 180 model")
    if mode == "padded":
        return Padded(compact)
    if mode != "fold":
        raise ValueError("unknown execution layout")
    return compact
