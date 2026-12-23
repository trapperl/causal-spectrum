# When should a binary model leave a question open?

The model **deferred 17,393 of 51,200 initial decisions**. We restarted it with two possible memories for each open case, a record of earlier support and new reports in a shuffled order. In the next 24 steps it revisited 13,891 cases and answered 8,976. Of those answers, 8,930 were correct.

The most informative test involved the 8,417 cases still open. When other devices relayed earlier reports, the model left all 8,417 open. When a separate set of sources supplied evidence, it revisited every one, answered 7,323 and got 7,288 right. A further 1,094 remained unresolved.

[Learned policies](defer-results/policies.json) · [First window](defer-results/deferral.json) · [Later returns](defer-results/late.json) · [Reproduce](#reproduce)

## What was learned

The [source study](SOURCES.md) grouped devices that tend to fail together. The [equivalence study](EVIDENCE.md) identified two states that fit the same three pairwise measurements. Here, the learner chooses when to answer and which reports to count after it decides to wait.

The [trainer](defer_train.py) compared 192 policies on 15,360 simulated trials. It used the earlier intact recurrent states as training targets. No label specified when to wait or reopen a case. We supplied four choices that define the search space.

- Count support by device or by previously learned source group.
- After deferral admit evidence from new sources, old sources, both or neither. A reading that both memories predict identically cannot vote.
- Require an initial lead of one through four votes. A lead of four means always wait because only three reports arrive initially.
- Require a later lead of one through six votes. An answer after deferral requires a newly admitted report.

The objective charged 1,000 units for a wrong answer, 50 for a still-open case and one per waiting step, including the full 24 steps for an open case. These are our experimental choices. They make mistakes more expensive than leaving a question open. The learner chose to count source groups, answer initially at a lead of two, admit only new group evidence after waiting and require a lead of three to commit later. A lead of three can mean four votes against one. It need not mean unanimity.

The comparison assumes fixed physical states and known device identities. The learner can choose a rule from the supplied family. It does not invent the possibility of abstaining, discover a new sensory modality or decide the cost of being wrong.

## How memory survives a restart

Each unresolved record contains a randomly assigned case identifier, two three-bit state codes, a signed vote margin and a bit mask of represented source groups. The two codes refer to saved 11-bit recurrent states. The record contains no scoring key or raw history.

The [replay process](defer_resume.py) loads the learned tables, policy, pending records and incoming reports. It matches reports to records by identifier. We deliberately shuffled the row order. The process sees one report per case per step and freezes an answer once committed. Its decisions, timing, admitted reports and ending support matched uninterrupted execution exactly. The study supplies the identifiers. Associating anonymous returns with their earlier cases would be another task.

The [test stream](defer_world.py) uses the previous five worlds and the same initial device reports as the source study. Each world contributes 1,024 held-out histories with ten fresh draws of source errors, order and measurements. These are paired simulations on 5,120 histories. The 51,200 trials are not independent real-world experiences.

For about 80% of trials, the nine remaining devices appeared at random steps between 5 and 24. Other reports repeated earlier votes or compared features that both candidates shared. The other 20% had no new distinguishing evidence in this window. The arrival schedule, true state and branch assignment were unavailable to the policy.

## Results after 24 steps

| Decision time | Cases | Correct | Wrong | Accuracy among answers |
|---|---:|---:|---:|---:|
| Immediate | 33,807 | 33,350 | 457 | 98.65% |
| After waiting | 8,976 | 8,930 | 46 | 99.49% |
| Still open | 8,417 | — | — | — |
| All answers | 42,783 | 42,280 | 503 | 98.82% |

The median delayed decision occurred at step 15 among the cases that received a delayed answer. The first possible new device appeared at step 5. The actual delay depends on the simulated schedule. In the 8,976 cases decided after waiting, the model corrected 1,176 wrong provisional guesses and overturned 12 correct ones. All 42,280 correct decisions also produced both correct forecasts after 16 further ordinary taps.

Waiting has a real cost. Of 17,393 provisional guesses that were postponed, 13,354 were already right. Of the 8,417 open cases at the first deadline, 5,588 would have been correct if we had kept the original guess. Abstentions are excluded from accuracy and counted explicitly below.

| Strategy | Correct | Wrong | Open | Fraction answered |
|---|---:|---:|---:|---:|
| Force the initial three-device majority | 46,704 | 4,496 | 0 | 100% |
| Defer and never revisit | 33,350 | 457 | 17,393 | 66.03% |
| Keep both candidates but erase the support margin | 37,146 | 480 | 13,574 | 73.49% |
| Count repeated reports as new votes | 46,942 | 3,922 | 336 | 99.34% |
| Fit a policy using only device identity | 42,213 | 756 | 8,231 | 83.92% |
| Learned policy | 42,280 | 503 | 8,417 | 83.56% |
| Learned policy, then force remaining decisions | 49,193 | 2,007 | 0 | 100% |
| More expensive delay and deferral | 46,788 | 2,401 | 2,011 | 96.07% |
| Cheaper deferral, no charge for delay | 34,731 | 113 | 16,356 | 68.05% |

The forced deadline uses final support, breaking ties with the initial majority. The last two rows refit the policies with costs (wrong, open, tick) of (1,000, 200, 4) and (1,000, 10, 0). The stricter fit deferred every initial judgment. Higher accuracy on answered cases alone cannot establish that one policy is better.

## When delayed evidence finally arrives

Of 17,393 deferred cases, 3,502 received only echoes and irrelevant reports. None was reopened. We then supplied their delayed original stream. Of 2,276 answers, 2,262 were correct. Every decision matched the corresponding run without the delay. This timing test is separate from the following experiment.

We restored all 8,417 open records at the 24-step boundary. The [later experiment](defer_late.py) used two paired continuations with 12 more reports each. Previously silent device identities were calibrated on separate past histories. One set simply relayed original readings. The other had fresh upstream errors independent of the original bank, with sharing inside the new bank. The source-group learner inferred the associations before the replay.

| Later evidence for the same 8,417 records | Reopened | Correct | Wrong | Still open |
|---|---:|---:|---:|---:|
| New device names, old reports | 0 | 0 | 0 | 8,417 |
| Separate sources | 8,417 | 7,288 | 35 | 1,094 |

Across the initial window and the separate-source continuation, 50,106 of 51,200 cases received answers. Of those 49,568 were right, giving 97.86% coverage and 98.93% accuracy among answers. The no-echo result depends on having calibrated the devices beforehand.

### A shared fault and a changed environment

When all original devices shared a single upstream source the model withheld judgment in all 51,200 trials, including many cases where the raw vote happened to be right. Relays did not change this. The later independent bank produced 44,617 answers, 44,441 correct, leaving 6,583 open. This was a separate stress test.

When we changed the source wiring without updating the model, it made 961 wrong decisions in the first window. Refitting the groups reduced that to 532. Detecting that its calibration has gone stale remains an open problem.

## Reproduce

Use Python 3.12 and NumPy 2.3.5 from the repository root. The prior checkpoints are in the repository.

~~~sh
python -m pip install numpy==2.3.5
python -m unittest discover -s binary -v
python binary/defer_train.py
python binary/defer_bench.py --workers 3
python binary/defer_late.py
python binary/defer_verify.py
~~~

The [benchmark](defer_bench.py) stores queues, returns, decisions and scores under `runs/defer`. Pass the same `--out` path to all four scripts for a separate run. The [verifier](defer_verify.py) independently reconstructs the primary and shared-fault decisions using the physical wiring as a scoring key. The [tests](test_defer_policy.py) compare online and training decisions for every policy in the search space.
