"""Integer accounting for hidden pixels and whole 28 by 28 drawings.

Every bitmap has bit 0 at the upper left, then increases along each row.
The functions use no learned judge, style table, or floating point arithmetic.
"""
from pathlib import Path
from xml.sax.saxutils import escape


def _check(*images):
    for image in images:
        if type(image) is not int or image < 0 or image.bit_length() > 784:
            raise ValueError("expected a nonnegative 784-bit integer bitmap")


def tally(truth: int, hidden: int, ink: int, committed: int) -> dict[str, int]:
    """Score only masked pixels. Missing an ink pixel counts even on abstention.

    An unresolved white pixel earns no true negative. In particular,
    tp + fp + wrong_white + tn + unresolved equals the hidden area.
    """
    _check(truth, hidden, ink, committed)
    ink &= hidden
    committed &= hidden
    if ink & ~committed:
        raise ValueError("uncommitted hidden ink")
    target = truth & hidden
    white = committed & ~ink
    return dict(
        pages=1,
        hidden=hidden.bit_count(),
        committed=committed.bit_count(),
        hidden_ink=target.bit_count(),
        committed_ink=ink.bit_count(),
        tp=(target & ink).bit_count(),
        fp=(ink & ~target).bit_count(),
        fn=(target & ~ink).bit_count(),
        tn=(white & ~target).bit_count(),
        wrong_white=(white & target).bit_count(),
        unresolved=(hidden & ~committed).bit_count(),
        unresolved_ink=(target & ~committed).bit_count(),
        stalled=int(ink == 0 and target != 0),
    )


def copy_stats(drafts: list[int], train: list[int]) -> dict[str, int]:
    """Exact copies and best unshifted ink Jaccard, floored per draft.

    An identical pair, including two blank images, scores 10,000 basis points.
    The sum includes repeats. A low overlap cannot rule out shifted copies.
    """
    if not train:
        raise ValueError("empty reference bank")
    _check(*train)
    _check(*drafts)
    bank = set(train)
    total = exact = 0
    for draft in drafts:
        if draft in bank:
            exact += 1
            total += 10000
        elif draft:
            total += max(10000 * (draft & other).bit_count()
                         // (draft | other).bit_count() for other in bank)
    return dict(drafts=len(drafts), exact=exact, unique=len(set(drafts)),
                empty=drafts.count(0), best_jaccard_bp_sum=total)


def _path(image):
    """One closed square per ink pixel in the original coordinate system."""
    segments = []
    while image:
        bit = image & -image
        y, x = divmod(bit.bit_length() - 1, 28)
        segments.append(f"M{x} {y}h1v1h-1Z")
        image ^= bit
    return "".join(segments)


def gallery(path, rows):
    """Keep every attempt in order. None marks failure and zero a blank draft."""
    if not rows or any(not pages for _, pages in rows):
        raise ValueError("each gallery row needs at least one draft")
    columns = min(10, max(len(pages) for _, pages in rows))
    label_width = max(140, 24 + 12 * max(len(label) for label, _ in rows))
    width = 48 + label_width + 124 * columns
    lines = sum((len(pages) + columns - 1) // columns for _, pages in rows)
    height = 82 + lines * 124
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}" font-family="sans-serif">',
        '<title>All drawing attempts in generation order</title>',
        f'<rect width="{width}" height="{height}" fill="#f0f4f3"/>',
        '<text x="24" y="40" font-size="21" font-weight="bold" '
        'fill="#19363e">All drawing attempts</text>',
    ]
    y = 64
    for label, pages in rows:
        _check(*(page for page in pages if page is not None))
        parts.append(f'<text x="24" y="{y + 61}" font-size="16" '
                     f'font-family="monospace" fill="#165a57">{escape(label)}</text>')
        for i, page in enumerate(pages):
            if i and i % columns == 0:
                y += 124
            x = 24 + label_width + (i % columns) * 124
            if page is None:
                parts.append(f'<g transform="translate({x} {y})">'
                             '<rect width="112" height="112" fill="#fce8df"/>'
                             '<text x="56" y="61" font-size="16" font-weight="bold" '
                             'text-anchor="middle" fill="#913212">FAILED</text></g>')
                continue
            parts.append(f'<g transform="translate({x} {y}) scale(4)">'
                         '<rect width="28" height="28" fill="white"/>'
                         f'<path fill="black" d="{_path(page)}"/></g>')
        y += 124
    parts.append("</svg>")
    Path(path).write_text("\n".join(parts) + "\n", encoding="utf-8")
