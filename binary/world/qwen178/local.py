"""Local queries use only the sealed, independently checked result."""
from pathlib import Path

from ..qwen177 import source
from ..qwen177.engine import Model
from . import guard
from .job import _sealed
from .layout import execute


def load(root=guard.OUT, device="cuda:0"):
    """Open the retained model in its tested mode without using the diagnostic tail."""
    root = Path(root)
    guard.reserve(root)
    state = guard.load_state(root)
    m, private = state["metrics"], state["private"]
    if (m["status"] != "complete" or m["task"] != "fold178" or not m["held_pass"]
            or m["revision"] != source.REVISION or guard._parent() != private["source_manifest"]):
        raise ValueError("no completed, held-out passing 178 result")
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
