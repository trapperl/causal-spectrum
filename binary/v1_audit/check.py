"""Black-box acceptance checks for an adapter to the common V1 engine.

With no adapter this checks only public mathematics and the verifier itself.
No code from a production learner is imported here.
"""
import argparse
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
from tempfile import TemporaryDirectory

import contexts
import roles
import session


class Mismatch(Exception):
    pass


def compare(expected, reply, path="answer"):
    # Python otherwise considers True, 1 and 1.0 equal.
    if type(expected) is not type(reply):
        raise Mismatch(f"{path} has wrong type")
    if isinstance(expected, dict):
        if expected.keys() != reply.keys():
            raise Mismatch(f"{path} has unexpected or missing fields")
        for key, value in expected.items():
            compare(value, reply[key], path + "." + key)
    elif isinstance(expected, list):
        if len(expected) != len(reply):
            raise Mismatch(f"{path} has wrong length")
        for i, (a, b) in enumerate(zip(expected, reply, strict=True)):
            compare(a, b, f"{path}[{i}]")
    elif type(expected) not in (str, bool, int, type(None)) or expected != reply:
        raise Mismatch(f"{path} differs from the exact reference")


def strict_object(pairs):
    obj = dict(pairs)
    if len(pairs) != len(obj):
        raise Mismatch("duplicate JSON field")
    return obj


def reject_number(_):
    raise Mismatch("non-integer JSON value")


def decode(line):
    return json.loads(line, object_pairs_hook=strict_object,
                      parse_float=reject_number, parse_constant=reject_number)


def packets(suite):
    if suite in ("session", "all"):
        yield from session.script()
    if suite in ("math", "all"):
        for f in (contexts, roles):
            for req, want in f.cases():
                yield "math", req, want


def self_check():
    session.hand_checks()
    frames = list(packets("all"))
    for _, query, answer in frames:
        for item in (query, answer):
            compare(item, decode(json.dumps(item)))
    # The reference must catch removal of the source, stale reloads, incorrect
    # legal actions and extra training on an unexecuted future.
    responses = [r for p, q, r in frames if p == "start" and q["op"] == "query"]
    first, reversed_goal, masked, withdrawn, restored = responses[:5]
    compare(first, restored)
    if [x["action"] for x in (first, reversed_goal, masked)] != [0, 2, 1]:
        raise ArithmeticError("goal or legal actions")
    if first["pen"] != withdrawn["pen"] or first["draw_x"] == withdrawn["draw_x"]:
        raise ArithmeticError("source isolation")
    if first["joint"][0][0] != [31, 110] or first["name_zero"][0] != [31, 72]:
        raise ArithmeticError("forward and inverse must use the same joint law")
    changed = responses[-1]
    if changed["rig"] != [[9, 7], [1, 3], [3, 9]] or changed["pen_left"][0] != [16, 33]:
        raise ArithmeticError("incorrect update path")
    for wrong in (withdrawn, changed, masked, dict(first, action=False),
                  dict(first, extra=True), dict(first, donor_ids=[])):
        try:
            compare(first, wrong)
        except Mismatch:
            continue
        raise ArithmeticError("false acceptance")
    for bad in ('{"a":1,"a":0}', '[0.0]', '[NaN]'):
        try:
            decode(bad)
        except Mismatch:
            continue
        raise ArithmeticError("invalid JSON number or field accepted")
    return len(frames)


def run_adapter(command, suite, root):
    # A new process must load the original checkpoint on every fork. We pass
    # only this directory and the current request, never a future observation.
    root.mkdir(exist_ok=True, parents=True)
    count = 0
    with TemporaryDirectory(dir=root, prefix="v1-check-") as tmp:
        directory = Path(tmp).resolve()
        process = None
        previous = None
        try:
            for name, request, expected in packets(suite):
                if name != previous:
                    if process is not None:
                        finish(process)
                    process = subprocess.Popen(command, stdin=subprocess.PIPE,
                                               stdout=subprocess.PIPE, text=True,
                                               env=dict(os.environ, V1_AUDIT_DIR=str(directory)))
                    previous = name
                count += 1
                try:
                    if hasattr(signal, "alarm"):
                        signal.alarm(30)
                    process.stdin.write(json.dumps(request, separators=(",", ":")) + "\n")
                    process.stdin.flush()
                    line = process.stdout.readline(65537)
                    if not line.endswith("\n") or len(line) > 65536:
                        raise Mismatch("missing or oversized answer")
                    compare(expected, decode(line))
                    if request["op"] == "save":
                        slot = directory / request["slot"]
                        if not slot.is_file() or slot.stat().st_size == 0:
                            raise Mismatch("checkpoint file missing")
                except (ValueError, Mismatch, BrokenPipeError) as exc:
                    raise Mismatch(f"{name} message {count} ({request['op']}): {exc}") from exc
                finally:
                    if hasattr(signal, "alarm"):
                        signal.alarm(0)
            if process is not None:
                finish(process)
        finally:
            if process is not None and process.poll() is None:
                process.kill()
                process.wait()
    return count


def reply_timeout(signum, frame):
    raise Mismatch("adapter did not reply within 30 seconds")


def finish(process):
    process.stdin.close()
    if process.wait(timeout=10) != 0:
        raise Mismatch("adapter exited unsuccessfully")
    if process.stdout.read(1):
        raise Mismatch("adapter emitted an unsolicited reply")
    process.stdout.close()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--suite", choices=("all", "math", "session"), default="all")
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--self-test", action="store_true")
    mode.add_argument("--examples", action="store_true")
    mode.add_argument("--adapter", nargs=argparse.REMAINDER,
                      help="last argument, command and arguments for a local adapter")
    args = p.parse_args()
    size = self_check()
    if args.self_test:
        print(f"Oracle self-test passed ({size} public messages). V1 has not been evaluated.")
    elif args.examples:
        for proc, req, want in packets(args.suite):
            print(json.dumps(dict(process=proc, request=req, expected=want), sort_keys=True))
    else:
        if not args.adapter:
            p.error("provide an adapter command")
        if hasattr(signal, "alarm"):
            signal.signal(signal.SIGALRM, reply_timeout)
        count = run_adapter(args.adapter, args.suite, Path("runs"))
        print(f"Adapter matched {count} public messages ({args.suite}). "
              "Source review and held-out evaluation are separate.")


if __name__ == "__main__":
    try:
        main()
    except (Mismatch, subprocess.TimeoutExpired) as exc:
        sys.exit(f"V1 verification failed: {exc}")
