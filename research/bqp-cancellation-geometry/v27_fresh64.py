"""Fixed four-seed replication of the final 64-variable dense benchmark."""
from time import perf_counter
from cancellation_geometry_v27 import (
    dense_links, exact_from_residues, factor_width, planted_scramble, recover,
)


def main():
    for seed in range(270001, 270005):
        linked, clean, variables, blocks = dense_links(8, seed)
        reference, _, _ = exact_from_residues(clean, variables, max_width=16)
        phase, _ = planted_scramble(linked, variables, blocks, "dense", seed + 100)
        reduced, active, stats, prep = recover(phase, variables, draws=1024, seed=seed + 200)
        width = factor_width(reduced, active)
        result = "over cap"
        if width <= 16:
            start = perf_counter()
            answer, _, _ = exact_from_residues(reduced, active, max_width=16)
            assert answer == reference
            result = f"exact gap {answer}, solve seconds {perf_counter()-start:.4f}"
        print(f"seed {seed}, width {factor_width(phase,variables)} -> {width}, "
              f"register {stats['register dim']}, terms {len(phase)} -> {len(reduced)}, "
              f"prep seconds {prep:.4f}, {result}", flush=True)


if __name__ == "__main__":
    main()
