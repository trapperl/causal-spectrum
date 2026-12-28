# 157 · Find a group and revise its role

**Passed. All 22 cells met their gates: 640 of 640 scored keys, with no invalid implementation.** Ran once at `57addb6`, as [requested](../../requests/157-hidden-groups.md). [Design](../../desk/157.md) · [Math](../../desk/157-math.md) · [Implementation](../../binary/GROUPS157.md) · [Aggregate summary](summary.json)

## What the owner's mathematics changed

These are implementation and accounting tests under exact, controlled access. A correct program was expected to pass. A pass shows the code does what the mathematics says. It does not show discovery from passive or noisy data such as photos.

- **Alternating signed readings with witness bisection** found the three interacting switches among 1,024 on every key. On the one challenge built to defeat simpler methods, every simple control failed. Strong single and pair effects sat on every switch, and the method recovered the triple on 32 of 32 keys at both sizes, at about 130 readings per key at 1,024 switches. The single-switch scan, raw endpoint bisection and a random triple recovered it on 0 keys. Where no such distractors existed, raw bisection tied it.
- **The finite substitution rule (equality of normalized rows)** grouped the four chess spellings into exactly two roles. When the move was revealed, it split them into the four roles the new question requires, with no covered forecast changed. A frozen two-role model got both withheld moves wrong on every key.
- **A sparse signed row** picked out the two meaningful chess fields among 128 on every key. The individual-rate and within-board pairing controls could not find any input switch.
- **Supplied priors.** The held-out pendulum test is conditional completion: the evaluator completes the eighth corner from the other seven. The chess forecast for the withheld board uses a supplied rule family (a constant or one discovered input at a fixed move), which matches the construction.

## Run

| Item | Value |
|---|---|
| Commit | `57addb6f7cbb62b831699216923180b70ba8ee11`, clean checkout |
| Software | Python 3.12.3 standard library, g++ 13.3.0; no GPU, network or downloads |
| Stages | Unit checks passed. Smoke run: 20 non-scoring keys, all succeeded, 2 s. Full run: 640 keys. |
| Elapsed (full) | 18.3 s wall, 17.5 s CPU. The whole request, including smoke, took 20 s against a 29-minute cap. |
| Peak memory | 21 MiB driver, 152 MiB referee compile |
| Keys | 32 fresh 256-bit OS seeds per base cell, drawn after the unit gate. The manifest is kept private. |
| Local files | 4.9 MB, private |

## Results by cell

"Exact" means the address set and signed coefficient are both exactly right. Held-out scores count correct signed predictions on 64 cubes per key (2,048 per cell). Each key's 64 cubes share one model, so they are not independent discoveries.

| Cell | 64 switches | 1,024 switches | Gate |
|---|---:|---:|---:|
| A · physical meter | 32/32 | 32/32 | 31 |
| A · distractors | 32/32 | 32/32 | 31 |
| A · joint only | 32/32 | 32/32 | 31 |
| A · null (no false detection) | 32/32 | 32/32 | 32 |
| A2 · regime change repaired | 32/32 | 32/32 | 31 |
| A3 · hidden size 3 | 32/32 | 32/32 | 31 |
| A3 · hidden size 4 | 32/32 | 32/32 | 31 |
| A3 · hidden size 7 | 32/32 | 32/32 | 31 |
| A3 · hidden size 12 | 32/32 | 32/32 | 31 |
| A3 · two triples: true first term and flagged incomplete | 32/32 | 32/32 | 31 |
| B · chess, every requirement | 32/32 | 32/32 | 31 |

No key failed, abstained or ran out of budget in a primary arm. The null cells made no false detection in any arm, and every null held-out prediction was zero, which is correct.

### A · Meter, primary arm against controls

Exact recoveries out of 32 keys, then held-out correct out of 2,048.

| Challenge, switches | Groups | Scan | Raw bisection | Random triple | Zero | Supplied addresses |
|---|---|---|---|---|---|---|
| Physical, 64 | 32 · 2,048 | 32 · 2,048 | 32 · 2,048 | 0 · 1,024 | 0 · 1,024 | 32 · 2,048 |
| Physical, 1,024 | 32 · 2,048 | 1 · 1,056 | 32 · 2,048 | 0 · 1,024 | 0 · 1,024 | 32 · 2,048 |
| **Distractors, 64** | **32 · 2,048** | 0 · 1,024 | 0 · 1,024 | 0 · 1,024 | 0 · 1,024 | 32 · 2,048 |
| **Distractors, 1,024** | **32 · 2,048** | 0 · 1,024 | 0 · 1,024 | 0 · 1,024 | 0 · 1,024 | 32 · 2,048 |
| Joint only, 64 | 32 · 2,048 | 32 · 2,048 | 32 · 2,048 | 0 · 1,024 | 0 · 1,024 | 32 · 2,048 |
| Joint only, 1,024 | 32 · 2,048 | 2 · 1,088 | 32 · 2,048 | 0 · 1,024 | 0 · 1,024 | 32 · 2,048 |

Paired by key on held-out correct, the primary arm won 32, lost 0 and tied 0 against scan, raw bisection, random and zero on the distractor cells at both sizes. It tied raw bisection on every physical and joint-only key, so those cells give no advantage claim. The scan ran out of budget at 1,024 switches.

**Measurement cost per key, mean, primary arm.** Physical 91 and 145 readings at 64 and 1,024 switches. Distractors 88 and 130. Joint only 87 and 136. Null 256 and 256: all 32 attempts were spent before honestly returning unknown. Budgets were 328 and 376. Scoring used 512 judge readings per key, kept out of the learning budget.

### A2 · A new condition breaks the old law

| Model, 1,024 switches | Old regime | New regime |
|---|---:|---:|
| Frozen old rule | 1,024/1,024 | 0/1,024 |
| Repaired rule | 1,024/1,024 | 1,024/1,024 |
| Repair without the new condition (pooled rows) | 0/1,024 | 0/1,024 |

The 64-switch cell is identical. The repair found the exact new switch and both coefficient rows on 32/32 keys at each size. It cost a mean of 64 and 98 readings, against caps of 184 and 216. Every repair address was committed before any A2 scoring cube was shown.

### A3 · Unknown group size

The size was never given. Exact recovery was 32/32 at every size. Mean readings per key:

| Hidden size | 64 switches | 1,024 switches |
|---|---:|---:|
| 3 | 277 | 322 |
| 4 | 323 | 401 |
| 7 | 465 | 635 |
| 12 | 709 | 1,080 |

The cap was 2,296 at 64 switches and 2,632 at 1,024. On the deliberately broken two-triple family, the first product was a true term on 32/32 keys. The frozen product then mispredicted held-out cubes on every key, so all 64 keys were flagged incomplete. It predicted correctly on 1,593/2,048 and 1,596/2,048 cubes, the remainder being where the second triple was live. No completeness claim was made. A3 ran the primary learner only. The design gave it no controls.

### B · Chess

Totals over 32 keys at each size. The results at 64 and 1,024 switches are identical except for costs.

| Arm | Inputs exact | Fields exact | Concealed rows right (of 128) | Withheld moves right (of 64) | Four-move menus right (of 128) |
|---|---:|---:|---:|---:|---:|
| **Groups (substitution roles)** | **32** | **32** | **128** | **64** | **128** |
| Raw joint rows | 32 | 32 | 128 | — | — |
| Matched full log | 32 | 32 | 128 | — | — |
| Blocks without merging | 32 | 32 | 128 | — | — |
| Shuffled roles, same sizes | 32 | 32 | 62 and 64 | — | — |
| Individual rates | 0 | 0 | 0 | — | — |
| Within-board independent pairing | 0 | 0 | 0 | — | — |
| Move-indexed lookup | 32 | 32 | 128 | 0 (64 abstentions) | — |
| Frozen two-role model | 32 | 32 | 128 | 0 (64 wrong) | 73 and 84 |
| Supplied true fields (ceiling) | — | — | — | 64 | — |

- **Roles.** Two roles before the move was revealed and four after, on every key. All 256 action rows were preserved after refinement. Every certified substitution was verified, and none was wrong.
- **Ties.** Raw joint rows, the matched log and unmerged blocks tied the roles on concealed rows, as designed. Summed over 32 keys, the role models took about 2.9 KB, against 180 KB for the raw and matched logs. Against unmerged blocks they saved 128 bytes in total, 4 bytes per key.
- **Discovery cost.** Mean 31 bags per key at 64 switches and 39 at 1,024, under the cap of 69. That is 62 and 77 chess branches per key before caching. The referee compiled eight legal branches once per stage.
- **Decisions changed.** Against the frozen two-role model, both withheld moves changed on every key: 64 of 64 forecasts. The menu changed on 55 of 128 boards at 64 switches and 44 of 128 at 1,024.

## Worked traces (non-scoring development keys)

These come from the smoke keys, whose seeds are fixed in the request. No scored key is shown.

**A split (distractors, 64 switches).** Three random three-color cubes gave $D=0$. The fourth gave $D=-8928$, which is $-8\times1116$. Bisecting the first bin, the left half (7 switches) gave $D_{\rm left}=0$ and the right half (8 switches) gave $D_{\rm right}=-8928$. Since $0+(-8928)$ equals the parent contrast, the right half was kept, then halves of 4 and 2, and so on. Twelve splits isolated one switch per bin with $H=-8928$. That gives the stored coefficient of 8,928 eighths, which is 1,116, with the sign set by the base.

**A sparse question (chess, 64 switches).** The signed difference of the two endpoint bags had 64 distinct tuples. Conditioning on output fields 0, 1, 2, 36 and 78 halved the support to 32, 12, 4, 2 and 1 tuples. The signed total stayed zero until the last step, then became $-32$. Marginal pruning removed fields 0, 1 and 2, leaving fields 36 and 78, which were exactly the two hidden check and capture fields. The endpoint rows read on those two fields were $\{1,2\}$ against $\{0,3\}$, sixteen times each: equal against unequal pairs, with every single-field marginal at 50/50.

**A stale role.** With the move concealed, spellings 1 and 2 shared a role. Once move 0 was revealed, spelling 1 gave answer 3 and spelling 2 gave answer 0 on that move, so the old role was split. The roles went from $[0,1,1,0]$ to $[0,1,2,3]$. The restored menus, "check without losing the rook", were [move 0], none, none and [move 1], matching the legal-move truth.

## Limits

- Exact deterministic access was supplied: chosen switch settings, complete menus and no noise. Real recordings would need the statistical safeguards in [the math notes](../../desk/157-math.md), section 3.
- The physical meter is one exact transition at two special angles. The extra switches are artificial.
- Where raw bisection, scan or unmerged blocks tied, there is no advantage claim. The distractor cells are the clear separation.
- The chess forecast relies on a supplied one-input rule family. Cross-domain transfer was not tested.
