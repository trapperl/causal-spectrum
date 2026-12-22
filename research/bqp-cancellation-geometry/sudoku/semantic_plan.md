# After the irrelevant-table failure

The first freeze gave two inconclusive results after adding full unary tables. We added exact Cartesian factorization, deletion of free factors and projection with reverse witnesses for columns local to one factor. Retesting those two cases is development, not fresh evidence.

For fresh data use the first generator's make function with the seed replaced by the SHA-256 of semantic_blocks.py. Choose sizes 7 and 11 with alphabet 3, each with a satisfiable and a contradictory instance. Fuse a second constraint into each table. Pick one column of each hidden block and tie it to a private alias via an independently shuffled bijection, using a table which did not originally mention that block. Use a distinct table for each of these blocks. Include one more such pair for the leftover table. Interleave the columns and shuffle the rows. There are no standalone alias or full unary tables. The embedded constraints permit exactly the original solutions extended with their uniquely determined aliases.

Test the frozen alphabet-only compiler and the revised compiler, using the same equation engine on both outputs. Report the number of recovered hidden blocks by inspection of learned classes after inference. Check the full decoded assignment. This tests a specific structural hypothesis. It is not a broad measure of performance.
