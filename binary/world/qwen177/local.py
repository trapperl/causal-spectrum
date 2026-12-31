"""Offline structured inference after a completed job. Never publish the text."""
from pathlib import Path

import numpy as np

from . import guard, source
from .engine import Model
from .search import restore


def load(root=guard.OUT, device="cuda:0"):
    """Return a tokenizer and the exact sealed model. No automatic quantization."""
    root = Path(root)
    source.reserve(root)
    state = guard.load_state(root, "run")
    m = state["metrics"]
    if m["status"] != "complete" or m["revision"] != source.REVISION:
        raise ValueError("need a completed 177 job")
    plan = restore(source.CONFIG, state["private"]["frozen"])
    if plan.nbytes != m["search"]["tensor_bytes"]:
        raise ValueError("plan size mismatch")
    src = root / "compact" if m.get("reload_matched") else source.Source(root)
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(str(root / "source"), local_files_only=True,
                                        trust_remote_code=False)
    model = Model(src, plan, device)
    if m["fit"] == "resident" and str(device).startswith("cuda"):
        model.load()
    return tok, model


def complete(tokenizer, model, prompt, steps=8):
    """Small greedy query, recomputing each prefix. Returns only the continuation."""
    import torch
    tokens = tokenizer.encode(prompt, add_special_tokens=False)
    if not tokens or steps < 1 or len(tokens) + steps > 256:
        raise ValueError("need a nonempty prompt and at most 256 total tokens")
    generated = []
    with torch.inference_mode():
        for _ in range(steps):
            nxt = int(model.predict(np.array([tokens + generated])).argmax())
            if nxt == tokenizer.eos_token_id:
                break
            generated.append(nxt)
    return tokenizer.decode(generated, skip_special_tokens=True)
