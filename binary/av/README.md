# 169 stage 1 · real captions, pictures and sound

A first build of [design 169](../../desk/169.md) with the A59 review changes: stage 1 only, with exact and unpooled roles and no noise gate or walk. Results: [results/169-avcaps](../../results/169-avcaps/report.md).

- [prep.py](prep.py) decodes AVCaps clips with ffmpeg into 8 frames of 48×48 RGB and 8 one-second 8 kHz mono windows at the bin centres. It keeps up to 512 caption bytes and never reads the GPT caption field.
- [av.py](av.py) holds the learner, the comparison versions and the blind four-way matching. It is integer-only (Python integers). Raw fields are integer sensor statistics at first-block quartiles and caption byte runs of 3–6 bytes. Each learning problem (target test × visible senses) searches a panel of 32 fields, groups spellings by exactly equal response rows, and must beat its incumbent on both halves of a later wave. Published classes become fields for later waves.

```
python3 -B binary/av/prep.py INPUT_DIR TAPE_DIR FFMPEG
python3 -B binary/av/av.py TAPE_DIR OUT_DIR
```

Media, captions, features and models stay local. Only aggregates are published.
