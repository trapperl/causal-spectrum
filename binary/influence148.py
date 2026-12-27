"""Replay and intervene on one of eight examples at a time, using CPU only."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import resource
import subprocess
from time import perf_counter

import numpy as np

from binary import measure148, paired148, replay148, sheet148
from binary.strokes146 import ANIMALS


def run(folder, out, smoke=False):
    start = perf_counter()
    train, base, grids, verified = replay148.replay(folder, smoke)
    replacements, decoys = replay148.swaps(folder, smoke)
    rows, examples = {}, []
    checksums = {mode: sha256() for mode in ("free", "fixed", "position")}
    for i, name in enumerate(ANIMALS):
        original, fresh = train[i], replacements[i]
        free, fixed = paired148.generate(original, fresh, base[i], grids[i])
        point_base, point = paired148.position(original, fresh, grids[i])
        result = measure148.compare(original, fresh, decoys[i], base[i],
                                    free, fixed, point_base, point)
        for key, changes in (("free", free), ("fixed", fixed), ("position", point)):
            checksums[key].update(changes.tobytes())
            row = result[key]
            if (row["attempts"] != len(grids[i])*8*len(fresh)
                    or sum(row["changed_by_slot"]) != row["changed_dots"]
                    or sum(row["leader_histogram"]) != len(grids[i])):
                raise RuntimeError("unexpected paired totals")
        rows[name] = result
        # Selection was fixed before any comparison. Never render a training image.
        examples.append(free[:, 0, 0].copy())
    summary = measure148.summarize(rows)
    sheet148.render(out/"changes.png", base[:, 0], examples)
    return dict(smoke=smoke, baseline=verified, by_animal=rows, summary=summary,
                slots=8, draws_per_animal=len(base[0]), replacements=len(replacements[0]),
                reserved=[1374, 1376, 1384] if smoke else [77880, 77884, 77892],
                digests={k: h.hexdigest() for k, h in checksums.items()},
                peak_rss_kib_linux=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                seconds=round(perf_counter()-start, 3))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    args.out.mkdir(exist_ok=False, parents=True)
    git = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True)
    result = run(args.folder, args.out, args.smoke)
    result["revision"] = git.stdout.strip() if git.returncode == 0 else None
    (args.out/"summary.json").write_text(json.dumps(result, indent=2, allow_nan=False)+"\n")
    print("Development smoke" if args.smoke else "Verified 146 replay")
    print(json.dumps(result["summary"]["free"]["regions"]["score"]))


if __name__ == "__main__":
    main()
