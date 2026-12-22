# Construction control

On the twelve original grid cases a simple single path made a completion in every case, even without maps. These are development results. The test below asks how well this generalizes and whether map discovery helps.

For three fresh draws each with 4 and 5 digits missing, reuse the grid generator from map_transfer.py with indices 100 through 102. Also generate six examples from the cyclic 9×9 grid by doing 40 random trades. For each, choose two distinct digits, find a connected component of their occurrences via common rows, columns and boxes, and swap those occurrences. Choose the component containing a random occurrence. Use stream('trade',k,index) with k in 4,5 and indices 100 through 102. Erase all occurrences of k random digits. These trades preserve all requirements and need not yield distinct equivalence classes. No uniqueness assumption.

For every case compare the single path with and without certified symmetry reductions first. Also test the class heuristic after maps. Keep every result, count uncertified decisions, verify returned grids and retain unknown on failure. No recursive fallback. The generator and order of tests are known during design.
