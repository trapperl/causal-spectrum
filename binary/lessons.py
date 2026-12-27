"""Turn a player's own state into facts, and supply the example sentences.

This is the teacher. Its phrases are written by hand, with several wordings
for most facts. The learner never sees this file, only facts and sentences.
`kind` tells the learner which thought to voice: doing, next, reply, other,
feeling.
"""

PIECE = " pawn knight bishop rook queen king".split(" ")


def square(i):
    return "abcdefgh"[i & 7] + str((i >> 3) + 1)


def chess(ply, scale):
    """Facts for each thought at one chess move. `scale` is its own knight."""
    out, line = [], ply["line"]
    def act(m):
        t, x, i, j, promo, _ = m
        return ("castle" if t == 6 and abs(i-j) == 2 else "promote" if promo else
                "take" if x else "move")
    m = line[0]
    base = dict(game="chess")
    out.append(dict(base, kind="doing", act=act(m), piece=PIECE[m[0]], target=PIECE[m[1]],
                    square=square(m[3]), check=("", "check", "mate")[m[5]]))
    if len(line) > 1:
        r = line[1]
        out.append(dict(base, kind="reply", act=act(r), piece=PIECE[r[0]], target=PIECE[r[1]]))
    if len(line) > 2:
        n = line[2]
        out.append(dict(base, kind="next", act=act(n), piece=PIECE[n[0]], target=PIECE[n[1]],
                        check=("", "check", "mate")[n[5]]))
    if ply["other"]:
        o, gap = ply["other"], ply["score"]-ply["other_score"]
        out.append(dict(base, kind="other", act=act(o), piece=PIECE[o[0]], target=PIECE[o[1]],
                        gap="none" if gap*12 < scale else "small" if gap*2 < scale else "big"))
    s = ply["score"]
    out.append(dict(base, kind="feeling", state="mating" if s > 500000 else "lost" if s < -500000 else
                    "winning" if s > 2*scale else "ahead" if 3*s > scale else
                    "losing" if s < -2*scale else "behind" if 3*s < -scale else "even"))
    return out


def _buttons(move):
    m = set(move)
    pick = lambda a, b, x, y: x if a in m else y if b in m else ""
    return dict(go=pick("MOVE_FORWARD", "MOVE_BACKWARD", "forward", "back"),
                turn=pick("TURN_LEFT", "TURN_RIGHT", "left", "right"),
                slide=pick("MOVE_LEFT", "MOVE_RIGHT", "left", "right"),
                fire="yes" if "ATTACK" in m else "", use="yes" if "USE" in m else "",
                fast="yes" if "SPEED" in m else "")


def doom(row):
    base = dict(game="doom")
    out = [dict(base, kind="doing", **_buttons(row["now"])),
           dict(base, kind="next", **_buttons(row["next"]))]
    r = row["risk"]
    out.append(dict(base, kind="feeling", risk="low" if r < 30 else "some" if r < 60 else "high",
                    place="start" if row["place"] < 9 else "middle" if row["place"] < 25 else "end"))
    if row["considered"]:
        out.append(dict(base, kind="other", change="yes" if row["changed"] else ""))
    return out


def _body(f, pick, ing):
    """Name every button in play, in a fixed order, joined naturally."""
    say = []
    v = (lambda a, b: a if ing else b)
    if f["go"] == "forward":
        say.append(v("sprinting", "sprint") + " forward" if f["fast"] == "yes" else
                   v(pick("moving", "walking"), pick("move", "walk")) + " forward")
    elif f["go"] == "back":
        say.append(v("backing", "back") + " up")
    if f["slide"]:
        say.append(v("sidestepping", "sidestep") + " " + f["slide"])
    if f["turn"]:
        say.append(v("turning", "turn") + " " + f["turn"])
    if f["fire"] == "yes":
        say.append(v(pick("shooting", "firing"), pick("shoot", "fire")))
    if f["use"] == "yes":
        say.append(v("pressing", "press") + " the switch")
    if not say:
        return v(pick("waiting", "standing still"), pick("wait", "hold still"))
    return say[0] if len(say) == 1 else ", ".join(say[:-1]) + " and " + say[-1]


def phrases(f):
    """All sentences the teacher accepts for these facts."""
    found = set()
    # Enumerate the choices instead of sampling, so grading is exact.
    for bits in range(16):
        n = [0]
        def pick(*options):
            i = (bits >> n[0]) % len(options)
            n[0] += 1
            return options[i]
        found.add(_phrase(f, pick))
    return found


def _phrase(f, pick):
    kind = f["kind"]
    if f["game"] == "doom":
        if kind == "doing":
            return "I am " + _body(f, pick, True) + "."
        if kind == "next":
            return pick("Next I will ", "Then I plan to ") + _body(f, pick, False) + "."
        if kind == "other":
            return ("I am changing course because this helped in practice." if f["change"] == "yes"
                    else pick("I thought about changing course but I am staying on my route.",
                              "I could change course but my route looks better."))
        place = dict(start="near the start", middle="halfway through", end="close to the exit")
        return "I am " + place[f["place"]] + " and " + dict(
            low=pick("this looks safe", "all looks well"), some="something looks a little off",
            high=pick("I think I am in trouble", "this looks like trouble"))[f["risk"]] + "."
    p, t, a = f.get("piece"), f.get("target"), f.get("act")
    if kind == "doing":
        tail = {"": ".", "check": " and give check.", "mate": " and that is checkmate!"}[f["check"]]
        if a == "castle":
            return pick("I castle to protect my king", "I tuck my king away by castling") + tail
        if a == "promote":
            return ("I take the " + t + " and turn my pawn into a new piece" if t else
                    "I turn my pawn into a new piece") + tail
        if a == "take":
            return pick(f"I take the {t} on {f['square']} with my {p}",
                        f"My {p} captures the {t} on {f['square']}") + tail
        return pick(f"I move my {p} to {f['square']}", f"My {p} goes to {f['square']}") + tail
    if kind == "reply":
        who = pick("I expect them to ", "They will probably ")
        return who + dict(castle="castle", promote="turn a pawn into a new piece",
                          take=f"take my {t} with their {p}", move=f"move their {p}")[a] + "."
    if kind == "next":
        tail = {"": ".", "check": " with check.", "mate": " with checkmate!"}[f["check"]]
        return pick("Then I plan to ", "Next I want to ") + dict(
            castle="castle", promote="turn my pawn into a new piece",
            take=f"take their {t} using my {p}", move=f"move my {p}")[a] + tail
    if kind == "other":
        what = dict(castle="castling", promote="promoting my pawn",
                    take=f"taking the {t} with my {p}", move=f"moving my {p}")[a]
        return "I also thought about " + what + dict(
            none=pick(", which looked just as good.", " and it was very close."),
            small=" but this looked a little better.", big=" but this looked much better.")[f["gap"]]
    return dict(mating="I can see checkmate!", lost="I cannot stop checkmate.",
                winning=pick("I think I am winning.", "I feel I am far ahead."),
                ahead="I think I am a little ahead.", even=pick("The game looks even.", "It is a close game."),
                behind="I think I am a little behind.",
                losing=pick("I think I am losing.", "I feel I am far behind."))[f["state"]]
