"""Evaluate Claude's frozen, unforced integer joins on their original pixels.

No part discovery or fitting occurs here. Child references below zero encode
pixels, nonnegative references index joins. A role is local to its piece.
"""
import json
from pathlib import Path

if __package__:
    from .ink_bank import _reject_number, _unique_fields
else:
    from ink_bank import _reject_number, _unique_fields


UNKNOWN = -1
PIXELS = 784
ROOTS = 79
JOINS = PIXELS - ROOTS


class Roles:
    def __init__(self, programs, metadata):
        self._programs = programs
        self.metadata = metadata

    def role(self, piece_index, bitmap):
        """Evaluate only this root. Unseen subtrees never index a row as -1."""
        if type(piece_index) is not int or not 0 <= piece_index < ROOTS:
            raise ValueError('expected an integer piece index in 0..78')
        if type(bitmap) is not int or bitmap < 0 or bitmap.bit_length() > PIXELS:
            raise ValueError('expected a nonnegative 784-bit integer bitmap')
        stack = []
        for op in self._programs[piece_index]:
            if type(op) is int:
                stack.append((bitmap >> op) & 1)
            else:
                stride, table = op
                right = stack.pop()
                left = stack.pop()
                value = table[left * stride + right]
                if value == UNKNOWN:
                    return UNKNOWN
                stack.append(value)
        return stack[0]


def _supports(pieces):
    if len(pieces) != ROOTS:
        raise ValueError('expected 79 input pieces')
    masks = []
    used = 0
    for piece in pieces:
        if not piece:
            raise ValueError('empty piece')
        mask = 0
        for pixel in piece:
            if type(pixel) is not int or not 0 <= pixel < PIXELS:
                raise ValueError('invalid pixel')
            flag = 1 << pixel
            if used & flag:
                raise ValueError('duplicate pixel in role supports')
            used |= flag
            mask |= flag
        masks.append(mask)
    if used.bit_count() != PIXELS:
        raise ValueError('role supports must cover all 784 pixels')
    return masks


def _compile(roots, joins, masks):
    # Keep each subtree available until consumed once. Every child must be
    # an earlier live join or an unused pixel, excluding cycles and sharing.
    live = {-1-i: (1 << i, 2, 0, (i,)) for i in range(PIXELS)}
    for i, node in enumerate(joins):
        children = []
        for side in ('left', 'right'):
            ref = node[side]
            if type(ref) is not int or ref not in live:
                raise ValueError('invalid, forward or repeated child reference')
            child = live.pop(ref)
            if node[side + '_size'] != child[1]:
                raise ValueError('role table dimensions disagree with child alphabets')
            children.append(child)
        a, b = children
        # Claude exports a guess even for unsupported inputs. Zero count
        # must override that guess before any parent consumes the output.
        table = tuple(x if n else UNKNOWN for x, n in zip(node['cls'], node['count']))
        op = (node['right_size'], table)
        live[i] = (a[0] | b[0], node['roles'], 1 + max(a[2], b[2]),
                   a[3] + b[3] + (op,))

    if (any(type(i) is not int or i < 0 for i in roots)
            or set(roots) != live.keys()):
        raise ValueError('invalid, repeated or missing join root')
    if [live[i][0] for i in roots] != masks:
        raise ValueError('role roots differ from the ordered piece supports')
    stats = dict(roots=ROOTS, joins=JOINS, pixels=PIXELS,
                 max_depth=max(live[i][2] for i in roots),
                 root_roles=sum(live[i][1] for i in roots),
                 sum_roles=sum(j['roles'] for j in joins),
                 single_role_joins=sum(j['roles'] == 1 for j in joins),
                 cells=sum(len(j['cls']) for j in joins),
                 unknown_cells=sum(j['count'].count(0) for j in joins))
    return Roles(tuple(live[i][3] for i in roots), stats)


def _validate_join(node):
    fields = {'left', 'right', 'left_size', 'right_size', 'roles', 'cls', 'count'}
    if type(node) is not dict or set(node) != fields:
        raise ValueError('invalid role join fields')
    a, b, n = node['left_size'], node['right_size'], node['roles']
    if any(type(x) is not int or not 1 <= x <= 127 for x in (a, b, n)):
        raise ValueError('invalid alphabet size')
    cls, counts = node['cls'], node['count']
    if (type(cls) is not list or len(cls) != a * b or n > len(cls)
            or type(counts) is not list or len(counts) != len(cls)):
        raise ValueError('wrong role table dimensions')
    if (any(type(x) is not int or not 0 <= x < n for x in cls)
            or any(type(x) is not int or x < 0 for x in counts)):
        raise ValueError('invalid role or observation count')
    if sum(counts) != 700000:
        raise ValueError('expected 700000 training observations per join')
    if len({x for x, count in zip(cls, counts) if count}) != n:
        raise ValueError('declared role with no observation')


def load_roles(path, pieces):
    """Validate the full forest and require matching piece order."""
    masks = _supports(pieces)
    with Path(path).open(encoding='utf-8') as stream:
        obj = json.load(stream, object_pairs_hook=_unique_fields,
                        parse_float=_reject_number, parse_constant=_reject_number)
    if (type(obj) is not dict or set(obj) != {'format', 'note', 'roots', 'joins'}
            or type(obj['note']) is not str or obj['format'] != 'claude-roles-v1'):
        raise ValueError('expected a claude-roles-v1 export')
    roots, joins = obj['roots'], obj['joins']
    if (type(roots) is not list or len(roots) != ROOTS
            or type(joins) is not list or len(joins) != JOINS):
        raise ValueError('expected 79 roots and 705 joins')
    for node in joins:
        _validate_join(node)
    return _compile(roots, joins, masks)
