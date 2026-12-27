"""Replay the saved chess games, learn a phrase quotient and test pre-move intent."""

import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "results/play-and-tell"
sys.path.insert(0, str(ROOT))
from chess_spectrum import Player, Referee, address_key, packed, uci
from effect_rows import EffectTable
from words_spectrum import doom_report, key, lessons, teach


def names(menu):
    """Derive SAN from the legal menu, retaining disambiguation, checks and promotions."""
    result = {}
    for move, (_, edit, response) in menu.items():
        t, captured, _ = edit
        word = uci(move)
        start, end = word[:2], word[2:4]
        if t == 6 and abs((move & 63)-((move >> 6) & 63)) == 2:
            text = "O-O" if end[0] == "g" else "O-O-O"
        else:
            text = "  NBRQK"[t].strip()
            if t == 1:
                text = start[0] if captured else ""
            else:
                rivals = [uci(m)[:2] for m, (_, e, _) in menu.items()
                          if m != move and e[0] == t and ((m ^ move) & 4032) == 0]
                if rivals:
                    text += (start[0] if all(s[0] != start[0] for s in rivals) else
                             start[1] if all(s[1] != start[1] for s in rivals) else start)
            text += ("x" if captured else "") + end
            if len(word) == 5:
                text += "=" + word[4].upper()
        if response[0]:
            text += "+" if response[2] else "#"
        if text in result:
            raise ValueError("Duplicate SAN")
        result[text] = move
    return result


def games(text):
    """Only the repository's plain PGN export. Reject annotations and variants."""
    for block in text.split('[Event "')[1:]:
        headers, body = block.strip().split("\n\n")
        tags = dict(re.findall(r'^\[(\w+) "([^"]*)"\]$', headers, re.M))
        words = [w for w in body.split() if not re.fullmatch(r"\d+\.", w)]
        if words.pop() != tags["Result"] or int(tags["OpeningPlies"]) != 8:
            raise ValueError("Unexpected game export")
        yield (int(tags["Round"]), int(tags["OpeningNumber"]),
               int(tags["White"].startswith("Stockfish")), words)


def describe(menu, move):
    _, (piece, taken, _), (check, _, live, _) = menu[move]
    return piece, taken, move & 63, (move >> 6) & 63, move >> 12, check*(2-live)


def facts(description, kind):
    t, x, i, j, promo, check = description
    act = ("castle" if t == 6 and abs(i-j) == 2 else "promote" if promo else
           "take" if x else "move")
    value = dict(game="chess", kind=kind, act=act, piece=lessons.PIECE[t], target=lessons.PIECE[x])
    if kind != "reply":
        value["check"] = ("", "check", "mate")[check]
    if kind == "doing":
        value["square"] = lessons.square(j)
    return value


def archive_check(engine, before, menu, moves, index, item, scale):
    """Validate the old explanations against the archive separately from learning."""
    by_name = names(menu)
    ranked = item["candidates"]
    if (item["played"] != moves[index] or item["played"] != ranked[0][0]
            or item["what_followed"] != moves[index+1:index+3]
            or len(by_name) != len(ranked) or set(by_name) != {k for k, _ in ranked}
            or any(type(score) is not int for _, score in ranked)
            or any(a[1] < b[1] for a, b in zip(ranked, ranked[1:]))):
        raise ValueError("Archived move lists or scores disagree")
    line, history = [], before.copy()
    for word in item["expected_line"]:
        _, current = engine.inspect(history)
        move = packed(word)
        line.append(describe(current, move))
        history.append(move)
    if history[index] != by_name[item["played"]]:
        raise ValueError("Forecast starts with the wrong move")
    row = dict(line=line, other=describe(menu, by_name[ranked[1][0]]),
               score=ranked[0][1], other_score=ranked[1][1])
    derived = {f["kind"]: f for f in lessons.chess(row, scale)}
    counts = Counter(positions=1, candidates=len(ranked))
    for old in item["commentary"]:
        f = derived[old["facts"]["kind"]]
        counts["utterances"] += 1
        counts["facts_match"] += int({k: v for k, v in f.items() if v} == old["facts"])
        counts["teacher_accepts"] += int(old["sentence"] in lessons.phrases(f))
    return counts


def positions(engine, game, examples=None, archive=None, scale=None):
    number, _, side, words = game
    history = []
    for i, word in enumerate(words):
        _, menu = engine.inspect(history)
        target = names(menu)[word]
        if i >= 8 and i % 2 == side:
            if examples and (number, i+1) in examples:
                archive.update(archive_check(engine, history, menu, words, i,
                                             examples[number, i+1], scale))
            reply = None
            if i+1 < len(words):
                _, following = engine.inspect(history+[target])
                reply = facts(describe(following, names(following)[words[i+1]]), "reply")
            yield i+1, menu, target, reply
        history.append(target)


def discover(engine, train):
    table = EffectTable(("edit", "response"))
    addresses, utterances = set(), set()
    for game in train:
        for _, menu, _, reply in positions(engine, game):
            if reply:
                utterances.add(key(reply))
            for move, (a, edit, response) in menu.items():
                addresses.add(a)
                table.add(a, "edit", edit)
                table.add(a, "response", response)
                d = describe(menu, move)
                utterances.update(key(facts(d, k)) for k in ("next", "doing"))
    table.freeze()
    labels = {a: table.label(a) for a in sorted(addresses)}
    return Player(labels), teach(map(dict, sorted(utterances))), table.audit()


def context(player, candidate, shared):
    a, _, response = candidate
    return (address_key(player.labels, a) if shared else a), response


def train_preferences(engine, train, player):
    forecasts = EffectTable(("observed_reply",))
    for game in train:
        for _, menu, target, reply in positions(engine, game):
            player.learn(menu, target)
            if reply:
                for shared in (0, 1):
                    h = shared, context(player, menu[target], shared)
                    forecasts.add(h, "observed_reply", key(reply))
    return forecasts.freeze()


def forecast(engine_rows, player, candidate, shared):
    h = shared, context(player, candidate, shared)
    row = engine_rows.row(h, "observed_reply")
    if not row:
        return None, 0
    top = max(row, key=lambda pair: pair[1])[0]
    return dict(top), engine_rows.support(h, "observed_reply")


def select(player, model, menu, command, share=True):
    """This interface sees the pre-move menu only. No recorded action or opponent reply."""
    options = {m: facts(describe(menu, m), "next") for m in menu}
    matches = model.restrict(command, options, share)
    return player.choose({m: menu[m] for m in matches} if matches else menu), bool(matches)


def trace_for(player, model, forecasts, menu, command):
    if not menu:
        raise ValueError("No legal move")
    chosen, accepted = select(player, model, menu, command)
    base = player.choose(menu)
    prediction, support = forecast(forecasts, player, menu[chosen], 1)
    return dict(command=command, accepted=accepted, default=uci(base), chosen=uci(chosen),
                default_effect=menu[base][1:], chosen_effect=menu[chosen][1:],
                default_ratio=player.ratio(menu[base]), chosen_ratio=player.ratio(menu[chosen]),
                saying=model.say(facts(describe(menu, chosen), "doing")),
                prediction=prediction, support=support,
                forecast_words=model.say(prediction) if prediction else None)


def evaluate(engine, test, player, model, forecasts, command, examples, scale):
    counts, archive, trace = Counter(), Counter(), []
    for game in test:
        for ply, menu, target, reply in positions(engine, game, examples, archive, scale):
            base = player.choose(menu)
            chosen, accepted = select(player, model, menu, command)
            literal, _ = select(player, model, menu, command, False)
            saying = model.say(facts(describe(menu, chosen), "doing"))
            intended = model.decode(command)
            prediction, support = forecast(forecasts, player, menu[chosen], 1)
            counts["positions"] += 1
            counts["accepted"] += int(accepted)
            counts["changed_from_unprompted"] += int(chosen != base)
            counts["changed_from_literal_only"] += int(chosen != literal)
            counts["prompted_matches_archive"] += int(chosen == target)
            counts["unprompted_matches_archive"] += int(base == target)
            counts["speaker_covered"] += int(bool(saying))
            if saying:
                actual = facts(describe(menu, chosen), "doing")
                counts["spoken_exact"] += int(model.decode(saying) == actual
                                              and saying in lessons.phrases(actual))
            if accepted:
                counts["intent_satisfied"] += int(facts(describe(menu, chosen), "next") == intended)
            if reply is not None:
                counts["archived_replies"] += 1
                for share, tag in ((0, "separate"), (1, "shared")):
                    pred, n = forecast(forecasts, player, menu[target], share)
                    counts[tag+"_covered"] += int(n > 0)
                    counts[tag+"_exact"] += int(pred == reply)
                if chosen == target:
                    counts["prompted_reply_available"] += 1
                    counts["prompted_reply_covered"] += int(support > 0)
                    counts["prompted_reply_exact"] += int(prediction == reply)
            if (chosen != base and len(trace) < 3 and saying and support
                    and all(game[0] != x["game"] for x in trace)):
                trace.append(dict(trace_for(player, model, forecasts, menu, command),
                                  game=game[0], ply=ply,
                                  observed_if_same_action=reply if chosen == target else None))
    if archive["positions"] != len(examples):
        raise ValueError("Unmatched archived positions")
    return dict(archived_explanations=archive, test=counts, examples=trace)


def study(engine, pgn, explanations, command, position=None):
    text, source = pgn.read_bytes(), explanations.read_bytes()
    archive = json.loads(source)
    examples = {(row["game"], row["ply"]): row for row in archive["examples"]}
    data = list(games(text.decode()))
    if (len(data) != 128 or any(g[:2] != (i+1, i//2) for i, g in enumerate(data))
            or len(examples) != 20):
        raise ValueError("Expected 64 paired openings and 20 explanation records")
    player, model, audit = discover(engine, data[32:80])
    forecasts = train_preferences(engine, data[80:], player)
    if position is not None:
        history = [packed(word) for word in position]
        if list(map(uci, history)) != position:
            raise ValueError("Invalid coordinate move")
        _, menu = engine.inspect(history)
        return trace_for(player, model, forecasts, menu, command)
    result = evaluate(engine, data[:32], player, model, forecasts, command, examples,
                      archive["knight_scale"])
    result.update(pgn_sha256=sha256(text).hexdigest(), explanations_sha256=sha256(source).hexdigest(),
                  command=command, detected=model.decode(command), phrases=model.audit(),
                  action_table=audit, reply_cells=forecasts.audit(), preference_examples=sum(player.accept.values()))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--hangar", type=Path)
    source.add_argument("--position", nargs="*", help="prior moves such as e2e4 e7e5")
    parser.add_argument("--intent")
    args = parser.parse_args()
    if args.hangar:
        if not args.intent:
            parser.error("Supply an exact learned phrase with --intent")
        report = doom_report(args.hangar, args.intent)
    else:
        with Referee() as engine:
            report = study(engine, DATA/"games.pgn", DATA/"explained-moves.json",
                           args.intent or "Next I want to move my knight.", args.position)
    text = json.dumps(report, sort_keys=True, indent=2)
    if args.out:
        args.out.write_text(text+"\n")
    else:
        print(text)


if __name__ == "__main__":
    main()
