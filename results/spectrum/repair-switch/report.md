# Four switches, integer response prediction

**The learned groups affected predictions.** At the final checkpoint all five seeds scored 8,192 correct answers out of 8,192 on the same panel of held-out layouts. Collapsing all coordinates into one group scored 28,121 out of 40,960 across seeds with half credit for ties. Exact equivalence reduced 1,296 measured histories to 16 response classes per seed. All 5,184 action rows per seed retained their measured distributions and support. The reduction preserved answers. The ablation tests the grouping of measurements.

[Method and limitations](../../../binary/SWITCH-SPECTRUM.md) · [Per-seed results, groups, witnesses and probes](summary.json)

| Setting | Correct | Tied or unseen | Total |
|---|---:|---:|---:|
| 80 batches, full | 40,168 | 792 | 40,960 |
| 80 batches, pooled control | 27,586 | 873 | 40,960 |
| 320 batches, full | 40,960 | 0 | 40,960 |
| 320 batches, half contrast | 40,960 | 0 | 40,960 |
| 320 batches, quarter contrast | 40,960 | 0 | 40,960 |
| 320 batches, blank | 0 | 40,960 | 40,960 |
| 320 batches, pooled control | 27,851 | 540 | 40,960 |

All five training streams matched the earlier input hashes. Seeds 11, 22, 33, 44 and 55 each saw 320 batches of 64 histories, with four interventions per history. The original 128 held-out layouts each provided 16 states and four actions. Repeated evaluation across seeds does not multiply the number of independent layouts.

**Caveats.** The exact targets were signs of visible change, a readout supplied to the learner. This differs from the original neural embedding objective. Dimming keeps pulse signs intact in these noiseless images. Blank histories produced abstentions on every decision and hence half credit, with no underlying recovery. This establishes no superiority to JEPA, general image understanding, or transfer to other systems.
