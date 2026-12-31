"""Use the sealed model only after successful held-out evaluation."""
from pathlib import Path

from ..qwen177 import source
from ..qwen177.engine import Model
from ..qwen178.layout import execute
from . import guard
from .job import _sealed


def load(root=guard.OUT, device="cuda:0"):
    root = Path(root)
    guard.reserve(root)
    state = guard.load_state(root)
    m, private = state["metrics"], state["private"]
    if (m["status"] != "complete" or m["task"] != "fold179" or not m["held_pass"]
            or m["net_saved_bytes"] <= 0 or m["revision"] != source.REVISION
            or guard._parent() != private["source_manifest"]):
        raise ValueError("no completed, held-out passing 179 reduction")
    plan = _sealed(root, source.CONFIG, private)
    if plan.nbytes != m["sealed_bytes"]:
        raise ValueError("sealed size mismatch")
    src = root / "compact" if m.get("reload_matched") else source.Source(guard.SOURCE)
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(str(guard.SOURCE / "source"), local_files_only=True,
                                        trust_remote_code=False)
    model = Model(src, plan, device)
    if m["fit"] == "resident" and str(device).startswith("cuda"):
        model.load()
    return tok, execute(model, private["layout"])
