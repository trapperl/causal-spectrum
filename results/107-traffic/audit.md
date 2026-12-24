# Independent check of the eight-transition graphs

The [scalar checker](../../binary/traffic_replay.py) reads the saved 107 graphs directly. It imports no training, simulator or graph runtime code. For each world it checks every assignment of three symbols to seven cells and both commands. There are 4,374 local cases per graph.

For signed displacements a and b, the center may receive a grain from −a or −b. A grain leaving the center can target a or b, and a rival may come from a−b or b−a. This accounts for all seven positions including the center. The reference rule accepts a single arrival into an empty site and blocks all competing arrivals to the same site. A grain cannot enter a site occupied at the start of the transition.

The [recorded check](replay.json) found zero mismatches across 69,984 graph-case pairs. None of the 16 graphs consulted any extra position. For these specific fitted directions and synchronous dynamics, equivalence at every local input implies equivalence of the simultaneous whole-board update. Applying that result repeatedly covers other action sequences with the same rules. This is a post-score check on these fitted graphs. It does not establish that training always succeeds on other directions or altered physics.

Run `python binary/traffic_replay.py` from the repository root.
