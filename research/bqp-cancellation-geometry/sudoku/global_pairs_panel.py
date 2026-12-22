"""Replay seven development boards. Use a bounded proposal per board."""
from .global_pairs import solve_grid
from .sudoku_checks import EXAMPLES, valid


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("enable assertions")
    for i, text in enumerate(EXAMPLES, 1):
        grid = tuple(map(int, text))
        status, answer, method = solve_grid(grid)
        assert status != "unsat"
        if answer:
            valid(answer, grid)
        print(i, status, method)
