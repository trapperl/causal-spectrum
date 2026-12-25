"""CPU set transformer. One query, key and value per surviving prefix per head.

All parameters are trained, including the token projection, attention and MLPs.
No position codes: changing the order of candidates must only reorder the scores.
"""
import json
from pathlib import Path

import numpy as np

HEADS = 4


def softmax(x):
    e = np.exp(x-x.max(axis=-1, keepdims=True))
    return e/e.sum(axis=-1, keepdims=True)


def initialize(seed, width, depth):
    rng = np.random.default_rng(seed)
    p = {}

    def linear(key, a, b, factor=1.):
        p[key] = (rng.standard_normal((a,b))*factor/np.sqrt(a)).astype('f')
        p[key+'b'] = np.zeros(b,'f')

    linear('input', 32, width)
    for i in range(depth):
        tag = str(i)
        linear(tag+'qkv', width, 3*width)
        linear(tag+'out', width, width, .5)
        linear(tag+'up', width, 2*width, np.sqrt(2))
        linear(tag+'down', 2*width, width, .5)
    linear('read', width, 1)
    return p


def forward(p, tokens, valid=None, *, tape=None):
    """Pre-norm attention blocks. Optional reverse-mode tape for training."""
    batch, length, _ = tokens.shape
    width = p['input'].shape[1]
    dim = width//HEADS

    def layer(x, key):
        a = x.reshape(-1, x.shape[-1])
        y = a @ p[key] + p[key+'b']
        if tape is not None:
            def backward(dy, grad):
                d = dy.reshape(y.shape)
                grad[key] = a.T @ d
                grad[key+'b'] = d.sum(0)
                return (d @ p[key].T).reshape(x.shape)
            tape.append(backward)
        return y.reshape(batch, length, -1)

    def norm(x):
        delta = x-x.mean(-1,keepdims=True)
        inv = 1/np.sqrt((delta*delta).mean(-1,keepdims=True)+1e-5)
        y = delta*inv
        if tape is not None:
            def backward(d, grad):
                return inv*(d-d.mean(-1,keepdims=True)-y*(d*y).mean(-1,keepdims=True))
            tape.append(backward)
        return y

    def attention(x):
        q, k, v = x.reshape(batch,length,3,HEADS,dim).transpose(2,0,3,1,4)
        scale = dim**-.5
        logits = (q @ k.swapaxes(-2,-1))*scale
        if valid is not None:
            logits = np.where(valid[:,None,None,:], logits, -1e9)
        a = softmax(logits)
        if tape is not None:
            def backward(d, grad):
                dy = d.reshape(batch,length,HEADS,dim).swapaxes(1,2)
                dv = a.swapaxes(-2,-1) @ dy
                da = dy @ v.swapaxes(-2,-1)
                ds = scale*a*(da-(a*da).sum(-1,keepdims=True))
                dq = ds @ k
                dk = ds.swapaxes(-2,-1) @ q
                return np.stack([dq,dk,dv],axis=2).swapaxes(1,3).reshape(x.shape)
            tape.append(backward)
        return (a @ v).swapaxes(1,2).reshape(batch,length,width)

    def relu(x):
        if tape is not None:
            tape.append(lambda d, grad: d*(x > 0))
        return np.maximum(x,0)

    def residual(start):
        if tape is not None:
            ops = tape[start:]
            del tape[start:]
            def backward(d, grad):
                return d+reverse(ops,d,grad)
            tape.append(backward)

    x = layer(tokens,'input')
    i = 0
    while str(i)+'qkv' in p:
        tag = str(i)
        pos = len(tape) if tape is not None else 0
        x = x+layer(attention(layer(norm(x), tag+'qkv')), tag+'out')
        residual(pos)
        x = x+layer(relu(layer(norm(x), tag+'up')), tag+'down')
        residual(pos+1)
        i += 1
    scores = layer(norm(x),'read')[...,0]
    return scores if valid is None else np.where(valid,scores,-1e9)


def reverse(tape, d, grad):
    for backward in reversed(tape):
        d = backward(d,grad)
    return d


def objective(p, x, valid, labels):
    tape, grad = [], {}
    logits = forward(p,x,valid,tape=tape)
    prob = softmax(logits)
    target = labels.astype(x.dtype)/labels.sum(1,keepdims=True).astype(x.dtype)
    loss = -(target*np.log(prob+1e-25)).sum()/len(x)
    reverse(tape, ((prob-target)/len(x))[...,None], grad)
    return loss, grad


def save(p, path):
    # Portable JSON with exact round-trip float32 parameter bytes.
    from base64 import b64encode
    data = {k: [a.shape,b64encode(a.astype('<f4').tobytes()).decode()] for k,a in p.items()}
    Path(path).write_text(json.dumps(data, separators=(',', ':'))+'\n')


def load(path):
    from base64 import b64decode
    data = json.loads(Path(path).read_text())
    return {k: np.frombuffer(b64decode(raw),'<f4').reshape(shape) for k,(shape,raw) in data.items()}
