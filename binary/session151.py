"""Local session storage. Serve a single anonymous card, never the answer key."""

import base64
from hashlib import sha256
import io
import json
import os
from pathlib import Path
from secrets import SystemRandom, token_hex
from tempfile import NamedTemporaryFile

import numpy as np
from PIL import Image

from binary import audit151, stats151


TOTAL = 100


def _read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _digest(*items):
    """Detect accidental edits to the session files across restarts."""
    return sha256(json.dumps(items, sort_keys=True, separators=(",", ":"),
                             allow_nan=False).encode()).hexdigest()


def _save(path, data):
    """Replace a response snapshot only when the new one is fully written."""
    text = json.dumps(data, allow_nan=False, separators=(",", ":"))+"\n"
    with NamedTemporaryFile("w", dir=path.parent, delete=False, encoding="utf-8") as f:
        temp = Path(f.name)
        f.write(text)
        f.flush()
        os.fsync(f.fileno())
    os.replace(temp, path)


def plan(attempts, rng=None):
    """Select by index alone, before generation. No matched twin in the deck."""
    if attempts < 7:
        raise ValueError("expected seven or more attempts per animal")
    rng = SystemRandom() if rng is None else rng
    key = []
    for animal in range(10):
        order = list(range(attempts))
        rng.shuffle(order)
        for source, ids in (("original", order[:4]), ("map", order[4:7]), ("human", range(3))):
            key.extend(dict(source=source, animal=animal, index=i) for i in ids)
    rng.shuffle(key)
    return key


def _png(page):
    if page.shape != (28, 28) or np.any((page != 0) & (page != 1)):
        raise ValueError("invalid binary card")
    stream = io.BytesIO()
    Image.fromarray(255*(1-page.astype(np.uint8))).save(stream, format="PNG")
    return base64.b64encode(stream.getvalue()).decode("ascii")


def create(folder, key, images, humans, features, metadata):
    """Create a new study once. Preparation has no access to owner responses."""
    folder = Path(folder)
    folder.mkdir(mode=0o700, parents=True, exist_ok=False)
    sources = dict(original=images[0], map=images[1], human=humans)
    cards, private = [], []
    for row in key:
        page = sources[row["source"]][row["animal"], row["index"]]
        ident = token_hex(16)
        cards.append(dict(id=ident, image=_png(page)))
        private.append(dict(row, id=ident))
    if len(cards) != TOTAL or len({c["id"] for c in cards}) != TOTAL:
        raise ValueError("invalid deck")
    session = _digest(cards, private, features, metadata)
    _save(folder/"key.json", dict(session=session, cards=private, features=features,
                                  preparation=metadata))
    _save(folder/"deck.json", dict(session=session, cards=cards))
    _save(folder/"answers.json", dict(session=session, locked=False, responses=[]))


def _validate(deck, state):
    cards, answers = deck["cards"], state["responses"]
    if (len(cards) != TOTAL or len({c["id"] for c in cards}) != TOTAL
            or deck["session"] != state["session"] or type(answers) is not list
            or len(answers) > TOTAL or state["locked"] is not (len(answers) == TOTAL)):
        raise ValueError("inconsistent session")
    if state["locked"] and state.get("digest") != _digest(state["session"], answers):
        raise ValueError("locked answers changed")
    for card, row in zip(cards, answers):
        if (card["id"] != row["id"] or type(row["label"]) is not int
                or not -1 <= row["label"] < 10):
            raise ValueError("invalid response or changed order")


def score(folder):
    """Only a complete locked response file can be joined with the key."""
    folder = Path(folder)
    state = _read(folder/"answers.json")
    if state.get("locked") is not True or len(state["responses"]) != TOTAL:
        raise ValueError("finish all 100 cards before scoring")
    deck = _read(folder/"deck.json")
    _validate(deck, state)
    key = _read(folder/"key.json")
    if (key["session"] != deck["session"]
            or key["session"] != _digest(deck["cards"], key["cards"], key["features"], key["preparation"])
            or [c["id"] for c in key["cards"]] != [c["id"] for c in deck["cards"]]):
        raise ValueError("answer key mismatch")
    audit, predictions, near = audit151.report(key["features"])
    joined, seen = [], set()
    for card in key["cards"]:
        src, y, i = card["source"], card["animal"], card["index"]
        item = (src == "human", y, i)
        if item in seen or type(i) is not int or not 0 <= i < predictions[src].shape[1]:
            raise ValueError("invalid or repeated card index")
        seen.add(item)
        joined.append(dict(source=src, animal=y, judge=int(predictions[src][y, i]),
                           near=bool(near[src][y, i])))
    human = stats151.summarize(joined, [r["label"] for r in state["responses"]])
    result = dict(preparation=key["preparation"], rating=human, automatic=audit)
    _save(folder/"summary.json", result)
    return result


class Session:
    """Serial access inside one local server. Each response consumes one card."""

    def __init__(self, folder):
        self.folder = Path(folder)
        self.deck = _read(self.folder/"deck.json")
        self.path = self.folder/"answers.json"
        _validate(self.deck, _read(self.path))

    def state(self):
        data = _read(self.path)
        _validate(self.deck, data)
        n = len(data["responses"])
        if n == TOTAL:
            report = score(self.folder)["rating"]
            rates = {k: dict(correct=r["owner"]["correct"], total=r["cards"],
                             unknown=r["owner"]["abstentions"]) for k, r in report["by_source"].items()}
            return dict(completed=TOTAL, locked=True, scores=rates, primary=report["primary"])
        c = self.deck["cards"][n]
        return dict(completed=n, locked=False, id=c["id"], image=c["image"])

    def answer(self, ident, label):
        if type(ident) is not str or type(label) is not int or not -1 <= label < 10:
            raise ValueError("invalid response")
        data = _read(self.path)
        _validate(self.deck, data)
        rows = data["responses"]
        if data["locked"] or self.deck["cards"][len(rows)]["id"] != ident:
            raise RuntimeError("stale card")
        rows.append(dict(id=ident, label=label))
        data["locked"] = len(rows) == TOTAL
        if data["locked"]:
            data["digest"] = _digest(data["session"], rows)
        _save(self.path, data)
        return self.state()
