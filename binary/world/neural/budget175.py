"""Measure live tensors without cloning models or materializing a checkpoint.

The forecast assumes paired FP32 AdamW with one two-moment state per trainable
parameter. Workspace and transient activations are checked by the live guard.
All numbers are bytes unless explicitly named as counts.
"""
from pathlib import Path

if __package__:
    from . import guard
else:
    import guard


SLOT = guard.LARGE_SLOT


def max_existing(disk=guard.DISK175):
    guard.check(disk in (guard.DISK175, guard.DISK176, guard.DISK183))
    metadata = 32*guard.MIB if disk == guard.DISK183 else 0
    return disk - 2*SLOT - guard.RESERVE - metadata - 1


MAX_EXISTING = max_existing()
# 1200 sources x 4 delays x 24 windows x 3 channels x 128 FP16 coordinates.
ERROR_BYTES = 1200 * 4 * 24 * 3 * 128 * 2
# Budget the packed census, eight live graph scopes, noise bank, tables and
# archive metadata separately. The writer also caps the actual serialized bytes.
EXTRA_BYTES = ERROR_BYTES + (4 + 8*4 + 16 + 4 + 16)*guard.MIB
# At most 32 MiB charged in growing.py at 16 KiB per direction. Only the
# correction weights, their moments and step counter require tensor storage.
MAX_DIRECTIONS = 2048
MAX_DIRECTIONS183 = 9216
WIDTH = 128


def _bytes(value):
    if isinstance(value, dict):
        return sum(_bytes(v) for v in value.values())
    if isinstance(value, (list, tuple)):
        return sum(_bytes(v) for v in value)
    if hasattr(value, 'numel') and hasattr(value, 'element_size'):
        return int(value.numel() * value.element_size())
    return 0


def _module(module):
    if module is None:
        return 0
    return sum(_bytes(t) for t in module.parameters()) + sum(_bytes(t) for t in module.buffers())


def _arm(arm):
    params = tuple(arm.model.parameters())
    trainable = [p for p in params if p.requires_grad]
    return dict(trainable_parameters=sum(int(p.numel()) for p in trainable),
                trainable_bytes=_bytes(trainable),
                frozen_bytes=sum(_bytes(p) for p in params if not p.requires_grad),
                buffer_bytes=sum(_bytes(b) for b in arm.model.buffers()),
                ema_bytes=_module(arm.model.target),
                anchor_bytes=_module(arm.anchor),
                gradient_bytes=sum(_bytes(p.grad) for p in trainable),
                optimizer_bytes=sum(_bytes(s) for s in arm.optimizer.state.values()),
                trainable_tensors=len(trainable))


def measure(arms, *, snapshot=None, peak_allocated=0, peak_reserved=0, disk=guard.DISK175):
    """Measure both arms and calculate eventual resident and on-disk costs.

    EMA is a subset of frozen parameters and buffers. Allocated and reserved
    peaks overlap. The projected resident estimate excludes transient storage
    and must be supplemented by actual allocator peaks during a full step.
    """
    guard.check(len(arms) == 2 and not arms[0].enhanced and arms[1].enhanced)
    reference, enhanced = map(_arm, arms)
    persistent, gradients = 0, 0
    for row in (reference, enhanced):
        weights = row['trainable_bytes']
        adam = max(2*weights + 4*row['trainable_tensors'], row['optimizer_bytes'])
        persistent += weights + adam + row['frozen_bytes'] + row['buffer_bytes']
        gradients += max(weights, row['gradient_bytes'])
    # The enhanced measurement anchor is materialized after warm-up.
    persistent += reference['anchor_bytes'] + max(enhanced['anchor_bytes'], enhanced['ema_bytes'])
    capacity = MAX_DIRECTIONS183 if disk == guard.DISK183 else MAX_DIRECTIONS
    remaining = capacity - len(getattr(arms[1].model, 'corrections', ()))
    guard.check(remaining >= 0)
    persistent += remaining * (WIDTH*12 + 4)
    gradients += remaining * WIDTH*4
    # Thousands of small tensor descriptors in addition to the raw bytes.
    overhead = 2048*capacity if disk == guard.DISK183 else 0
    return dict(reference=reference, enhanced=enhanced,
                peak_allocated_bytes=int(peak_allocated), peak_reserved_bytes=int(peak_reserved),
                snapshot_bytes=guard._ordinary(Path(snapshot)) if snapshot is not None else 0,
                projected_snapshot_bytes=persistent+EXTRA_BYTES+overhead,
                projected_training_bytes=persistent+gradients,
                slot_bytes=SLOT, max_existing_bytes=max_existing(disk))


def preflight(arms, existing_bytes, *, disk=guard.DISK175):
    """Reject impossible structural footprints before any training step."""
    guard.check(type(existing_bytes) is int and 0 <= existing_bytes <= max_existing(disk))
    report = measure(arms, disk=disk)
    for name in ('reference', 'enhanced'):
        row = report[name]
        guard.check(row['trainable_bytes'] == 4*row['trainable_parameters'] > 0)
    guard.check(report['projected_snapshot_bytes'] <= SLOT and
                report['projected_training_bytes'] < guard.ALLOC175)
    return report
