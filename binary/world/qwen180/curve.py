"""A stopping decision and a separate fixed rate curve. No selection from the tail."""
import numpy as np


def prefer_padded(compact, padded):
    """If both pass, spend mapping bytes only for a discovery improvement."""
    if padded["tv_vetoes"] or padded["net_saved_bytes"] <= 0:
        return False
    if compact["tv_vetoes"]:
        return True
    return (padded["fit_tv_max"] < compact["fit_tv_max"]
            and padded["fit_tv_mean"] <= compact["fit_tv_mean"]
            and padded["fit_kl_mean_nats"] <= compact["fit_kl_mean_nats"]
            and padded["fit_top1_changes"] <= compact["fit_top1_changes"])


def series(job, steps, oracle):
    """Return the index of the last retained step, or -1 for the original.

    The private tape, site mask and candidate key identify each counterexample
    and all its ancestors. Replay tests every site, including all prior witnesses.
    """
    m, state = job.m, job.private
    rows = m.setdefault("curve", [])
    masks = state.setdefault("witness_masks", {})
    done = {r["trial"]: r for r in rows}
    if len(done) != len(rows):
        raise ValueError("duplicate trial")
    witnesses = set(state.get("witnesses", []))

    def trial(number, kind, mode, role):
        label = f"{role}-{kind}-{number}-{mode}"
        if label in done:
            return done[label]
        n, k = steps[number] if kind == "mlp" else (0, 0)
        stats, failed = oracle(n, k, kind, mode)
        if (failed.dtype != np.bool_ or failed.shape != (stats["prefixes"],)
                or int(failed.sum()) != stats["tv_vetoes"]):
            raise ValueError("incomplete gate")
        if failed.any():
            masks[label] = np.packbits(failed).tobytes().hex()
            if role in ("proposal", "replay"):
                witnesses.update(map(int, np.flatnonzero(failed)))
                state["witnesses"] = sorted(witnesses)
                m["witnesses"] = len(witnesses)
        row = dict(stats, trial=label, role=role, kind=kind, mode=mode,
                   suffix_layers=n, removed_per_layer=k)
        rows.append(row)
        done[label] = row
        job.save(boundary=True)
        return row

    # All proposals are measured against the same original. At a veto, close
    # the decision before running any larger, potentially destructive points.
    layouts = []
    end = -1
    for j in range(len(steps)):
        r = trial(j, "mlp", "fold", "proposal")
        if r["tv_vetoes"] or r["fit_tv_max"] > 0.:
            # Same physical tensors. Pick the execution layout before any
            # evaluation data, even when the compact layout barely passes.
            wide = trial(j, "mlp", "padded", "proposal")
            if prefer_padded(r, wide):
                r = wide
            elif r["tv_vetoes"]:
                m["first_veto"] = j
                break
        layouts.append(r["mode"])
        end = j
    keep = end
    if end + 1 < len(steps):
        for j in range(end + 1):
            if trial(j, "mlp", layouts[j], "replay")["tv_vetoes"]:
                keep = min(keep, j-1)
    if "frozen" in state and state["frozen"] != keep:
        raise ValueError("attempt to change sealed decision")
    state["frozen"] = keep
    state["layout"] = layouts[keep] if keep >= 0 else "fold"
    m["sealed_layout"] = state["layout"] if keep >= 0 else "original"
    m.update(admitted_steps=keep+1, revoked_steps=end-keep,
             replayed_steps=end+1 if end+1 < len(steps) else 0,
             stop="first_veto" if end+1 < len(steps) else "end_of_schedule")
    job.save(boundary=True)

    # Larger folds and matched raw cuts have no path back to state["frozen"].
    for j in range(len(steps)):
        if j > end + 1:
            trial(j, "mlp", "fold", "diagnostic")
        trial(j, "mlp", "delete", "control")
        if f"proposal-mlp-{j}-padded" in done:
            trial(j, "mlp", "padded_delete", "control")
    for mode in ("mask", "wide_fold"):
        trial(0, "mlp", mode, "shape")
    for kind in ("single", "head", "kv"):
        for mode in ("delete", "fold", "mask", "wide_fold"):
            trial(0, kind, mode, "probe")
    state["curve_complete"] = True
    job.save(boundary=True)
    return keep
