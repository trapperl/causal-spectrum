"""Scan raw BF16 words once after validating the existing source. No inference."""
from collections import defaultdict
from math import prod

import numpy as np

from ..qwen177 import source
from . import blocks, entropy

BATCH_WORDS = 1 << 23


def read_slice(src, key, start, stop):
    """Release each CPU mapping before advancing past its slice."""
    import torch
    from safetensors import safe_open
    with safe_open(str(src.path / src.mapping[key]), framework="pt", device="cpu") as f:
        tensor = f.get_slice(key)[start:stop]
        if (tensor.dtype != torch.bfloat16 or not tensor.is_contiguous()
                or tensor.device.type != "cpu"):
            raise ValueError("unexpected source tensor storage")
        words = tensor.view(torch.int16).numpy().view(np.uint16)
        words.setflags(write=False)
        return words


def _role(key, shape):
    if len(shape) == 1:
        return "normalization"
    if key == "model.embed_tokens.weight":
        return "embedding"
    if key == "lm_head.weight":
        return "output"
    return key.split(".")[-2]


def _batches(read, key, shape, counts, check):
    rows = shape[0]
    if len(shape) == 2:
        rows = max(1, BATCH_WORDS // (shape[1] * blocks.LARGE)) * blocks.LARGE
    for start in range(0, shape[0], rows):
        check()
        stop = min(start+rows, shape[0])
        part = read(key, start, stop)
        if part.shape != (stop-start, *shape[1:]):
            raise ValueError("unexpected slice extent")
        counts += entropy.histogram(part)
        yield part
        del part


def survey(job, shapes, read, limit):
    result = blocks.Survey(shapes)
    by_role = defaultdict(list)
    per_tensor = job.private["tensor_entropy"] = []
    m = job.m
    expected = sum(prod(s) for s in shapes.values())
    m.update(tensors_expected=len(shapes), parameters_expected=expected,
             tensors_scanned=0, parameters_scanned=0, batch_words=BATCH_WORDS,
             cpu_only=True, gpu_used=False, fingerprint_seed=blocks.SEED,
             chunk_key_bits=blocks.CHUNK_BITS, vector_key_bits=64,
             limit_bits_per_weight=8*limit/expected)
    job.stage("bf16_scan")
    # Complete the largest arrays first and retain no model-sized tensor mappings.
    for key, shape in sorted(shapes.items(), key=lambda item: -prod(item[1])):
        counts = np.zeros(entropy.WORDS, dtype=np.int64)
        parts = _batches(read, key, shape, counts, job.check)
        if len(shape) == 1:
            for _ in parts:
                pass
        else:
            result.matrix(key, parts, job.check)
        summary = entropy.summarize(counts)
        if summary["parameters"] != prod(shape):
            raise ValueError("wrong histogram coverage")
        by_role[_role(key, shape)].append(summary)
        per_tensor.append(summary)
        m["tensors_scanned"] += 1
        m["parameters_scanned"] += summary["parameters"]
        if m["tensors_scanned"] % 32 == 0 or m["tensors_scanned"] == 1:
            job.save()
    m["entropy"] = entropy.combine(per_tensor)
    m["entropy_by_role"] = {name: entropy.combine(rows) for name, rows in by_role.items()}
    if (m["tensors_scanned"] != len(shapes) or m["parameters_scanned"] != expected
            or m["entropy"]["raw_bytes"] != 2*expected):
        raise ValueError("incomplete tensor survey")
    job.stage("distinct_counts")
    bound = result.finish(limit, job.check)
    if bound["total_bytes"] != 2*expected:
        raise ValueError("original size mismatch")
    m["bound"] = bound
    job.check()


def run(job, root, limit):
    storage = blocks.count_storage(source.SHAPES.values())
    job.m["count_storage"] = storage
    if storage["count_arrays_at_most"] + (4 << 30) > (16 << 30):
        raise MemoryError("insufficient room for the reader and scratch")
    job.stage("source_verify")
    src = source.Source(root, job.check)
    if 2 * sum(prod(s) for s in source.SHAPES.values()) != source.TENSOR_BYTES:
        raise ValueError("wrong pinned model size")
    job.m.update(host_limit=16 << 30, disk_limit=source.LIMIT,
                 original_bytes=source.TENSOR_BYTES, resident_limit=limit)
    survey(job, source.SHAPES, lambda k, i, j: read_slice(src, k, i, j), limit)
