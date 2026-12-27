# A18 follow-up on the same 26 Open Sans letters

**No held-out reading decision depended on an actual substitution.** The [first report](PICTURE-SPECTRUM.md) used a sum of per-part name shares. That vote can overcount linked evidence. Its 19/26 result cannot be credited to the substitution rule.

The [follow-up](picture_spectrum_checks.py) uses the same 112 training images, including the eight published human rabbits, and evaluates letters only. It checks the original grouping and training counts against the published learner. Exact lookup of the complete role tuple in the letter bank abstained **26/26**. A second reader repeatedly asks the block question that separates the most ordered pairs of surviving training pages. A page must agree with **every** answer so far. Stop when the survivors agree on one name, or abstain if unsupported or unresolved. This can stop before a later conflicting detail is seen.

| Block search | Minimum observations per interchangeable spelling | Merges | Distinct exchange pairs | Correct | Wrong | Abstained | Changed versus separate |
|---|---:|---:|---:|---:|---:|---:|---:|
| Original | 1 | 15 | 16 | 12 | 4 | 10 | 0 |
| Original | 2 | 1 | 1 | 12 | 4 | 10 | 0 |
| Joint prefix | 1 | 24 | 25 | 9 | 8 | 9 | 0 |
| Joint prefix | 2 | 0 | 0 | 9 | 8 | 9 | 0 |

The floor blocks sharing for sparse spellings while retaining their own evidence. Of 29 original spellings in nonsingleton classes, 25 had one example. The single surviving pair had three and six. In each row of the table, zero queries admitted a surviving page via a different interchangeable spelling.

**Permutation check.** Reassign observed spellings to class slots within the same block and exact support stratum, preserving class sizes and support, for integer seeds 0 through 31. Rebuild training and query roles together. With the original grouping and floor one, each shuffle introduced 10–16 false exchange pairs but none changed an answer. At floor two, 13 permutations left the single pair intact. For the joint-prefix search at floor one, two shuffles changed one answer each without increasing correct answers. With zero merges the control cannot move anything.

**Drawing check.** All 54 linked drafts were replayed exactly at floor one. Nine expansions chose a different spelling than the one initially sampled, across six drafts. Ten drafts differed from an unmerged replay. Repeating with floor two yielded two expansions in two drafts, and two changed drafts. Matching initial seeds does not ensure identical subsequent draws when pool sizes differ. Changed outputs establish neither safety outside the measured local contexts nor improved quality.

**Extended search.** Inside each candidate block of at most six coordinates, score a new bit by the total variation of its joint distribution with the current prefix from the product of their marginals. Compare integer numerators on the common training bank. This can detect dependence on combinations of earlier bits. It selected a different coordinate than a last-bit test in 74 within-block choices. Starting a new block from the most variable remaining bit also changes the search. Synergy spanning blocks can still be missed. These are exploratory checks on already examined data.

From the repository root with the same fonts as before, run `python3 binary/picture_spectrum_checks.py`. The JSON includes all permutation histograms, both reader audits and the original gallery replay. The SHA-256 of the training input must match `c1c340428c0b1352c030ee5889e8c26aff85ca3940436797d44ecc46427f9178` to reproduce these numbers.
