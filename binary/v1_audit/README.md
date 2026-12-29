# Independent checks for World Model V1

[Approved design](../../desk/world-model-v1.md) · [Implementation handoff](../../desk/astra.md)

Can a measured effect on the rig change an actual drawing choice, survive a restart, and disappear cleanly when we remove its source? This directory defines the answers for a **small, public fixture**. It owns no production learner, viewer, training split or private input. The link between two turn alphabets is supplied for this check. Useful transfer on real examples remains a separate claim.

## One example to inspect

The rig has three actions and a two-way motion reading. For action zero it recorded nine left turns and three right turns. With four counts on each side from the uniform parent, the chance of left is 13/20. The drawing has one left and two right observations for its first label. Use the rig distribution as eight extra counts. The probability of a left mark is then $(1+8\cdot13/20)/11=31/55$. The pen starts at column 10.

| Evidence available to the first label | Probability of left | Next column |
|---|---:|---:|
| Drawing alone | 5/11 | 11 |
| With the rig relation | 31/55 | 9 |
| With four further measured right turns on the rig | 16/33 | 11 |

The local drawing counts stay fixed. Learning on an imagined branch, losing an update on restart or retaining a stale borrowed row will change an answer. A transfer claim also needs a comparison on unseen drawings. This fixture has no artist trajectories and makes no claim about human stroke order.

## Run from the repository root

Python 3.12 standard library only. The reference uses exact integer ratios. The self-test verifies the hand calculations, the JSON interface and rejection of malformed or incorrect answers. **A self-test pass does not evaluate V1.**

~~~sh
python3 -B binary/v1_audit/check.py --self-test
python3 -B binary/v1_audit/check.py --examples
~~~

The examples command prints the public requests and expected responses in order. Use `--suite session` or `--suite math` before the mode to select just that section. To exercise an implementation, pass a local command and its arguments after `--adapter` as the final arguments. The runner executes it without a shell. Only a tested adapter that calls the actual model can support a V1 result. It may translate field names and expose diagnostics. It must not calculate substitute decisions or read the reference answers. I can also adapt the harness to a native trace.

## Adapter contract

One JSON object per line over standard input and output. Flush each reply. End on EOF and put diagnostics on standard error. Send only the fields shown by `--examples`. Fractions are reduced integer pairs with positive denominator. Floats, duplicate keys, extra fields, booleans for integers and unsolicited replies fail. On Linux a reply has 30 seconds. The runner supplies one temporary directory through `V1_AUDIT_DIR` below `runs/`. The contents are disposable. Use these public fixtures only.

### Shared session

[session.py](session.py) interleaves observations, asks for decisions before revealing outcomes and compares the live path with the same path after restoring into a fresh process. Fifty requests span four processes. No request carries the future observation with the query.

| Operation | Required behavior |
|---|---|
| `new` | Empty state. The source link starts enabled. |
| `observe_many`, `observe` | Add the specified events once. A unique ID identifies one real observation. A null turn supplies no count. A duplicate must return `{"ok":false}` and leave the state unchanged. |
| `query` | Return the exact current distributions and decisions without training. The goal and menu affect the action choice only. |
| `link` | Enable or withdraw the rig's contribution to the pen prior. Preserve the underlying observations. |
| `save`, `load` | Use the file named by `slot` in the temporary directory. Archive any required dependencies with it. Loading replaces the working state. Saving must not change decisions. |

Successful mutations reply with `{"ok":true}`. The two named files are snapshots of the same changing model. The run starts anew from the earlier snapshot to test another possible future. Contents must remain usable independently of the last loaded snapshot.

For a rig event, `key` is an applied action ID. For a pen event, it is a supplied label. The turn is 0 for left and 1 for right. The fixture uses fixed routing to isolate the count arithmetic. From the observed counts and the weight-eight backoff in V1, return the following query fields.

| Fields | Meaning |
|---|---|
| `rig`, `pen` | Observed [left, right] counts in increasing key order. No borrowed counts. |
| `rig_left`, `action` | Left probability by action under a uniform parent. Pick the legal action most likely to produce the requested turn, ties by lower action ID. |
| `donor_ids` | Sorted available rig event IDs supporting the first action row when linked, empty when withdrawn. |
| `pen_left`, `draw_x` | Use rig action zero as parent when linked, uniform otherwise. Each label gets its own row. Choose 9 for a left majority or tie and 11 otherwise. |
| `joint`, `name_zero` | Smoothed label marginal under a uniform parent times the corresponding conditional turn distribution. Report label by turn, then the posterior probability of label zero for each visible turn. Naming and drawing must use this same law. |

### Mathematical cases

[contexts.py](contexts.py) gives five checks of the shared-context operator. It computes the equivalent direct vote over all 70 four-bit views, with source and action restrictions, exclusion by original, unequal multiplicities and an empty-view fallback. [roles.py](roles.py) gives eight exact finite relations. It checks delayed distinctions, equal marginals with different joint consequences, links to successor roles, incomplete evidence, residual inverses and a difference below ordinary floating-point precision. The requests describe complete laws where stated. Equality on sparse recordings never inherits that guarantee.

The checks are transparent engineering fixtures. They cannot by themselves detect hard-coded responses or establish that the production model discovers the right routing. Review the source and the checkpoint dependencies. Report how many natural decisions used a certified substitution, empirical evidence sharing, a tentative forecast or an abstention. Keep zero contributions visible.
