"""Audit the native learner and replay saved decisions. Linux x86-64, GCC and binutils."""
import argparse
import ast
from collections import Counter
import json
from math import gcd
import os
import platform
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
SOURCE = HERE / "echo.cpp"
FP = re.compile(r"\b(?:float|double|__float\d+|_Float\d+|float\d+_t|atof|strto[df]|sto[df]|"
                r"(?:exp2?|log(?:2|10)?|pow|sqrt|cbrt|sin|cos|tanh)[fl]?)\b")
LITERAL = re.compile(r"(?<![\w.])(?:\d+\.(?!\.)|\.\d+|\d+[eE][-+]?\d+|0[xX][\da-fA-F.]+[pP])")
VECTOR = re.compile(r"\b(?:[xyz]?mm\d+|st\(\d+\)|mxcsr)\b")
CODE = re.compile(r"^\s*[0-9a-f]+:\s+([\w.]+)\s*(.*)$")


def source_check(text):
    # Audit the project's code, excluding comments, character and string literals.
    tokens = re.sub(r'''//[^\n]*|/\*.*?\*/|"(?:\\.|[^"\\])*"|'(?:\\.|[^'\\])*' ''',
                    " ", text, flags=re.S | re.X)
    bad = FP.search(tokens) or LITERAL.search(tokens)
    if bad:
        raise ValueError(f"Floating-point token in native source: {bad.group()}")


def clock_check():
    tree = ast.parse((HERE / "echo_clocks.py").read_text())
    for node in ast.walk(tree):
        if (isinstance(node, ast.Div)
                or isinstance(node, ast.Constant) and isinstance(node.value, (float, complex))
                or isinstance(node, ast.Name) and node.id in {"float", "complex"}):
            raise ValueError(f"Floating-point clock preprocessing: {ast.dump(node)}")


def checkpoint_check(path):
    def reject(value):
        raise ValueError(f"Noninteger checkpoint number: {value}")

    def exact(value):
        n = int(value)
        if abs(n) >= 1 << 53:
            raise ValueError(f"Encode large integers as strings for the browser: {value}")
        return n

    return json.loads(path.read_bytes(), parse_int=exact, parse_float=reject, parse_constant=reject)


def observations(path):
    """Reconstruct the empirical conditional rows directly from the training observations."""
    counts = Counter()
    with path.open() as rows:
        for line in rows:
            fields = line.split()
            side, _, _, move = map(int, fields[:4])
            src, dst = move & 63, (move >> 6) & 63
            b, q = list(map(int, fields[4:68])), list(map(int, fields[68:132]))
            flip = 56 if side < 0 else 0
            extra = []
            for k, (x, y) in enumerate(zip(b, q)):
                if k not in (src, dst) and x != y:
                    extra.extend([(k ^ flip) - (src ^ flip), side*y])
            target = "abcdefgh"[dst % 8] + str(1 + dst // 8)
            stem = fields[-1].rstrip("+#").replace(target, "@", 1)
            if stem.startswith("abcdefgh"[src % 8] + "x"):
                stem = "%" + stem[1:]
            patch = (side*q[src], side*q[dst], len(extra)//2, *extra, *map(ord, stem))
            base = ((abs(b[src])*2 + bool(b[dst]))*8 + (move >> 12))*64
            dx = min(6, max(0, dst % 8 - src % 8 + 3))
            dy = min(6, max(0, side*(dst // 8 - src // 8) + 3))
            counts[base, patch] += 1
            counts[base + 1 + 7*dx + dy, patch] += 1
    return counts


def partition_check(state, training_rows):
    _, edits, classes, keys = state[:4]
    if len(set(map(tuple, edits))) != len(edits):
        raise ValueError("Duplicate outcomes")
    rows = set()
    for best, *pairs in classes:
        ids, counts = pairs[::2], pairs[1::2]
        if (len(ids) != len(counts) or not counts or ids != sorted(set(ids)) or min(ids) < 0
                or max(ids) >= len(edits) or min(counts) <= 0 or gcd(*counts) != 1
                or best != ids[counts.index(max(counts))]):
            raise ValueError("Invalid class distribution")
        rows.add(tuple(pairs))
    if len(rows) != len(classes) or {k[1] for k in keys} != set(range(len(classes))):
        raise ValueError("Equal distributions should share exactly one class")
    if len({k[0] for k in keys}) != len(keys):
        raise ValueError("Ambiguous context")
    recovered = Counter()
    for key, index, scale in keys:
        if scale < 1:
            raise ValueError("Missing count evidence")
        row = classes[index]
        for outcome, weight in zip(row[1::2], row[2::2]):
            recovered[key, tuple(edits[outcome])] = weight * scale
    if recovered.total() != 2 * 196121:  # each demonstration has a coarse and a fine key
        raise ValueError("Unexpected training count")
    if training_rows and recovered != observations(training_rows):
        raise ValueError("Recovered evidence differs from the training stream")
    print("Checked", len(keys), "contexts,", len(classes), "distinct distributions and",
          len(edits), "outcomes.", flush=True)


def split_check(model):
    """Validate retained split evidence and which input columns each ablation can use."""
    features = {4: range(40), 5: range(5, 40), 6: range(16),
                8: range(31), 9: range(11), 10: range(10, 31)}
    for key, available in features.items():
        tree = model[key]

        def visit(i, prior):
            feature, cut, right, rate, hits, n = tree[i]
            if not (0 < n <= 6000000 and 0 <= hits <= min(n, 196121)):
                raise ValueError("Invalid training count")
            if rate != (hits * 65536 + prior * 32) // (n + 32):
                raise ValueError("Wrong smoothed leaf rate")
            if feature == -1:
                return i + 1
            if feature not in available or not 0 <= cut < 255 or visit(i + 1, rate) != right:
                raise ValueError("Invalid partition or access to withheld input")
            left_hits, left = tree[i + 1][-2:]
            other_hits, other = tree[right][-2:]
            if left + other != n or left_hits + other_hits != hits:
                raise ValueError("Lost evidence across a split")
            delta = left_hits * n - left * hits
            if 2 * delta**2 <= n * left * other:
                raise ValueError("Split failed the integer gain threshold")
            return visit(right, rate)

        if visit(0, 2048) != len(tree):
            raise ValueError("Unreachable nodes")
    print("Checked all six trees, including ablation boundaries and integer gains.", flush=True)


def retention_check(watch, model):
    if watch[1:7] != model[1:7] or watch[8:] != model[8:]:
        raise ValueError("Self-play changed transition evidence or frozen trees")
    if watch[0] != [[1, 196121, 0]] or model[0] != [[1, 196121, 2048]]:
        raise ValueError("Unexpected number of examples or games")
    if watch[7] != [[0, 0, 0]] * 16 or len(model[7]) != 16:
        raise ValueError("Unexpected outcome table")
    for j, (value, signed, support) in enumerate(model[7]):
        if not abs(signed) <= support <= 4096 * 2048:
            raise ValueError("Outcome count out of bounds")
        score = (abs(signed) * 256 // (support + 4096 * 32)) * (-1 if signed < 0 else 1)
        if 6 <= j <= 10:
            score -= model[7][j-5][0]
        if j in (11, 12):
            score -= model[7][1][0]
        if j == 12:
            score -= model[7][11][0]
        if value != score:
            raise ValueError("Wrong outcome contrast")


def clock_redaction(exe, model, source, times):
    """Vary only the hidden answers. Preserve the mask of observed clock labels."""
    with tempfile.TemporaryDirectory() as work:
        root = Path(work)
        shutil.copyfile(model, root / "model.json")
        stripped, inverted = root / "rows", root / "times"
        with source.open() as moves, times.open() as durations, stripped.open("w") as a, inverted.open("w") as b:
            for move, answers in zip(moves, durations, strict=True):
                r = move.split()
                r[3], r[68:132], r[-1] = "0", ["0"] * 64, "?"
                print(*r, file=a)
                c = list(map(int, answers.split()))
                if c[-1] >= 0:
                    c[-1] = 0 if c[-1] >= 2 else 2
                print(*c, file=b)

        def predictions(rows, clocks):
            subprocess.run([exe, "clock", root, rows, clocks], check=True)
            return [line.split() for line in (root / "clock.tsv").read_text().splitlines()[1:]]

        before = predictions(source, times)
        after = predictions(stripped, inverted)
        if not before:
            raise ValueError("No timing forecasts")
        for a, b in zip(before, after, strict=True):
            if a[:2] != b[:2] or a[2] == b[2] or a[3:] != b[3:]:
                raise ValueError(f"Clock prediction changed after hiding answers at {a[:2]}")
        print("Redacted move, successor and notation, inverted labels, and matched",
              len(before), "timing forecasts.", flush=True)


def code_check(exe):
    # A deliberately stronger constraint than no floating arithmetic. Even a
    # vector copy would fail, hence the general-register-only compiler flag.
    listing = subprocess.check_output(["objdump", "-d", "--no-show-raw-insn", "-Mintel", exe], text=True)
    n = 0
    for line in listing.splitlines():
        match = CODE.match(line)
        if match:
            n += 1
            op, args = match.groups()
            if op.startswith("f") or VECTOR.search(args):
                raise ValueError(f"Floating-point or vector instruction: {line}")
    if not n or "file format elf64-x86-64" not in listing:
        raise ValueError("Unable to decode the executable")
    imports = subprocess.check_output(["nm", "-DC", "--undefined-only", exe], text=True)
    for line in imports.splitlines():
        if FP.search(line):
            raise ValueError(f"Floating-point import: {line}")
    return n


def run():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", nargs="?", default=HERE.parent / "results/spectrum/echo", type=Path)
    parser.add_argument("--binary", type=Path, help="inspect and use this general-register-only executable")
    parser.add_argument("--training-rows", type=Path, help="reconstruct the complete transition evidence")
    parser.add_argument("--clock-inputs", type=Path, nargs=2, metavar=("ROWS", "CLOCKS"),
                        help="check timing predictions with observed targets removed or inverted")
    options = parser.add_mutually_exclusive_group()
    options.add_argument("--code-only", action="store_true", help="check arithmetic before training")
    options.add_argument("--model-only", action="store_true", help="skip the game ledgers")
    args = parser.parse_args()
    if platform.machine() != "x86_64":
        parser.error("Machine-code check requires x86-64")
    source_check(SOURCE.read_text())
    clock_check()
    with tempfile.TemporaryDirectory() as directory:
        # Reuse the writable path Python identified even when /tmp is absent.
        env = dict(os.environ, TMPDIR=directory)
        exe = Path(directory) / "echo"
        if args.binary:
            exe = args.binary.resolve()
        else:
            subprocess.run(["g++", "-std=c++17", "-O3", "-mgeneral-regs-only", SOURCE, "-o", exe], check=True, env=env)
        count = code_check(exe)
        print(f"Inspected {count} instructions and the native source. No x87 or vector registers.", flush=True)
        if not args.code_only:
            watch = checkpoint_check(args.results / "watch.json")
            model = checkpoint_check(args.results / "model.json")
            retention_check(watch, model)
            partition_check(model, args.training_rows)
            split_check(model)
            if args.clock_inputs:
                clock_redaction(exe, args.results / "model.json", *args.clock_inputs)
            cmd = ["node", HERE / "echo_check.js", exe, args.results.resolve()]
            subprocess.run(cmd + (["--model-only"] if args.model_only else []), check=True, env=env)


if __name__ == "__main__":
    run()
