"""169 stage 1: one recursive swap learner over real captions, frames and sound.

Integer arithmetic only in the learner (Python ints, no floats). The model sees
decoded sensor bytes and caption bytes, never labels, word lists, encoders or
pretrained features. Design: desk/169.md with the A59 review changes. Stage 1
has exact and unpooled roles only: no noise gate, no forecast walk.

    python3 -B binary/av/av.py TAPE_DIR OUT_DIR

Writes OUT_DIR/report.md and OUT_DIR/metrics.json (aggregates only). No network.
"""
import array
import hashlib
import json
import os
import random
import sys
import time
from math import gcd
from multiprocessing import Pool

L = 1 << 24
FR, W, SR, BINS = 48, 48, 8000, 8
IMG = BINS * FR * W * 3
PCM = BINS * SR * 2
REC = 1 + IMG + PCM
FORMATS = ('T', 'I', 'S')
NT = 64                 # target tests per format
PANEL = 32
WAVE = 192
FIRST = 192
MARGIN = L * L // 1024  # per reading
UNIFORM = (L // 2, L // 2)


def h(s):
    return int(hashlib.sha256(s.encode()).hexdigest(), 16)


# ================================================================ sensors (integer)
def image_stats(img):
    acc = [[0] * 11 for _ in range(16)]
    prev = None
    for f in range(BINS):
        fr = img[f * 6912:(f + 1) * 6912]
        lum = [(2 * fr[3 * p] + 5 * fr[3 * p + 1] + fr[3 * p + 2]) >> 3 for p in range(2304)]
        for y in range(48):
            cy = (y // 12) * 4
            for x in range(48):
                p = y * 48 + x
                r, g, b = fr[3 * p], fr[3 * p + 1], fr[3 * p + 2]
                a = acc[cy + x // 12]
                l = lum[p]
                a[0] += r
                a[1] += g
                a[2] += b
                a[3] += l
                if g > r and g > b:
                    a[4] += 1
                if b > r and b > g:
                    a[5] += 1
                if r > g > b:
                    a[6] += 1
                a[7] += max(r, g, b) - min(r, g, b)
                e = abs(lum[p + 1] - l) if x < 47 else 0
                if y < 47:
                    e += abs(lum[p + 48] - l)
                a[8] += e
                if prev is not None:
                    a[9] += abs(l - prev[p])
                a[10] += 1
        prev = lum
    groups = {1: [list(range(16))], 4: [[i] for i in range(16)], 2: []}
    for gy in range(2):
        for gx in range(2):
            groups[2].append([(2 * gy + dy) * 4 + 2 * gx + dx for dy in range(2) for dx in range(2)])
    names = ('r', 'g', 'b', 'lum', 'green', 'blue', 'warm', 'sat', 'edge', 'motion')
    out = {}
    for g, cells in groups.items():
        for ci, members in enumerate(cells):
            s = [sum(acc[m][k] for m in members) for k in range(11)]
            for k, nm in enumerate(names):
                out[f'I|{nm}.{g}.{ci}'] = (1000 * s[k] if k in (4, 5, 6, 9) else s[k]) // s[10]
    return out


def audio_stats(present, pcm):
    out = {'S|present': 1 if present else 0}
    a = array.array('h')
    a.frombytes(pcm)
    per = []
    for w in range(BINS):
        x = a[w * SR:(w + 1) * SR]
        n = len(x)
        per.append((sum(abs(v) for v in x) // n,
                    sum(abs(x[i] - x[i - 1]) for i in range(1, n)) // n,
                    sum(abs(x[i] - x[i - 4]) for i in range(4, n)) // n,
                    sum(abs(sum(x[i:i + 16])) for i in range(0, n, 16)) // n,
                    sum(1 for i in range(1, n) if (x[i] >= 0) != (x[i - 1] >= 0))))
    for k, nm in enumerate(('level', 'hf', 'mf', 'lf', 'zc')):
        col = [p[k] for p in per]
        out[f'S|{nm}.mean'] = sum(col) // BINS
        out[f'S|{nm}.max'] = max(col)
        out[f'S|{nm}.min'] = min(col)
    lev = [p[0] for p in per]
    out['S|hfratio'] = sum(1000 * p[1] // (p[0] + 1) for p in per) // BINS
    out['S|lfratio'] = sum(1000 * p[3] // (p[0] + 1) for p in per) // BINS
    out['S|quiet'] = sum(1 for v in lev if v < 30)
    out['S|trend'] = sum(lev[4:]) - sum(lev[:4])
    out['S|spread'] = max(lev) - min(lev)
    return out


def clip_stats(args):
    tape, i = args
    with open(tape, 'rb') as f:
        f.seek(i * REC)
        rec = f.read(REC)
    s = image_stats(rec[1:1 + IMG])
    s.update(audio_stats(rec[0] == 1, rec[1 + IMG:]))
    return s, hashlib.sha256(rec[1:1 + IMG]).hexdigest()


def ngrams(text):
    b = text.lower().encode('utf-8')
    return {'T|' + b[i:i + n].hex() for n in range(3, 7) for i in range(len(b) - n + 1)}


def show(f):
    if f.startswith('T|'):
        return 'T:' + repr(bytes.fromhex(f[2:]).decode('utf-8', 'replace'))
    return f


# ================================================================ integer laws
def apportion(w):
    tot = sum(w)
    scale = L - len(w)
    q = [x * scale // tot + 1 for x in w]
    rem = [x * scale % tot for x in w]
    for i in sorted(range(len(w)), key=lambda i: (-rem[i], i))[:L - sum(q)]:
        q[i] += 1
    return tuple(q)


def smooth(n0, n1, p):
    return apportion([L * n0 + 8 * p[0], L * n1 + 8 * p[1]])


def mix(a, b):
    return apportion([a[0] + b[0], a[1] + b[1]])


def loss(q, y):
    return 2 * (L - q[y]) ** 2


def cell_loss(q, n0, n1):
    return n0 * loss(q, 0) + n1 * loss(q, 1)


# ================================================================ learner (fork-shared state)
G = {}


def counts(mask, y):
    n1 = (mask & y).bit_count()
    return mask.bit_count() - n1, n1


def cells_of(key, universe):
    cells = [((), universe)]
    for f in key:
        vals = G['fields'][f]
        cells = [(sp + (v,), m & vm) for sp, m in cells for v, vm in vals if m & vm]
    return cells


def fit_key(key, fitrows, y, root):
    cells = []
    for sp, m in cells_of(key, G['universe']):
        n0, n1 = counts(m & fitrows, y)
        if n0 + n1:
            cells.append((sp, m, n0, n1))
    roles, rid = {}, []
    for i, (sp, m, n0, n1) in enumerate(cells):
        g = gcd(n0, n1)
        rid.append(roles.setdefault(i if G['unmerged'] else (n0 // g, n1 // g), len(roles)))
    if len(roles) < 2:
        return None
    pooled = [[0, 0] for _ in roles]
    for (sp, m, n0, n1), r in zip(cells, rid):
        pooled[r][0] += n0
        pooled[r][1] += n1
    return dict(key=key, cells=[(sp, m, r) for (sp, m, n0, n1), r in zip(cells, rid)],
                fc=[smooth(a, b, root) for a, b in pooled], nroles=len(roles), spellings=len(cells))


def part_loss(part, rows, y):
    tot = 0
    for m, q in part:
        mm = m & rows
        if mm:
            tot += cell_loss(q, *counts(mm, y))
    return tot


def rule_loss(rule, rows, y, fallback):
    tot, covered = 0, 0
    for sp, m, r in rule['cells']:
        mm = m & rows
        if mm:
            tot += cell_loss(rule['fc'][r], *counts(mm, y))
            covered |= mm
    return tot + part_loss(fallback, rows & ~covered, y)


def rule_bytes(rule):
    return 64 + 8 * len(rule['key']) + 16 * rule['spellings'] + 8 * rule['nroles']


def solve(args):
    pid, wave = args
    prob = G['problems'][pid]
    y = G['y'][prob['target']]
    disc = G['disc']
    root = prob['root']
    rootpart = [(G['universe'], root)]
    base = part_loss(rootpart, disc, y)
    raw = G['eligible'][pid]
    roles = [f for f in G['role_fields'] if G['role_ok'](f, prob)]
    scored = []
    for f in raw + roles:
        r = fit_key((f,), disc, y, root)
        if r is not None:
            scored.append((-(base - rule_loss(r, disc, y, rootpart)), str(f), f))
    scored.sort()
    rset = set(roles)
    rolelist = [f for _, _, f in scored if f in rset][:8]
    rawlist = [f for _, _, f in scored if f not in rset]
    panel = rolelist + rawlist[:PANEL - 8 - len(rolelist)]
    rest = sorted(set(raw) - set(panel))
    if rest:
        hh = h(f'{pid}|{wave}')
        k, step = hh % len(rest), 1 + (hh >> 64) % len(rest)
        for _ in range(len(rest)):
            if len(panel) >= PANEL:
                break
            f = rest[k]
            if f not in panel:
                panel.append(f)
            k = (k + step) % len(rest)
    rank = {f: i for i, (_, _, f) in enumerate(scored)}
    top = sorted(panel, key=lambda f: rank.get(f, 10 ** 9))[:8]
    keys = [(f,) for f in panel]
    keys += [(panel[i], panel[j]) for i in range(len(panel)) for j in range(i + 1, len(panel))]
    t = top
    keys += [(t[a], t[b], t[c]) for a in range(len(t)) for b in range(a + 1, len(t)) for c in range(b + 1, len(t))]
    keys += [(t[a], t[b], t[c], t[d]) for a in range(len(t)) for b in range(a + 1, len(t))
             for c in range(b + 1, len(t)) for d in range(c + 1, len(t))]
    short = []
    for key in keys:
        r = fit_key(key, disc, y, root)
        if r is None:
            continue
        s = base - rule_loss(r, disc, y, rootpart)
        if s > 0:
            short.append((s * 10 ** 6 // rule_bytes(r), -rule_bytes(r), str(key), key, r))
    short.sort(reverse=True)
    part = G['parts'][pid]
    halves = G['halves'][wave]
    inc = [part_loss(part, hv, y) for hv in halves]
    best = None
    for _, nb, _, key, r in short[:64]:
        now = [rule_loss(r, hv, y, part) for hv in halves]
        if now[0] < inc[0] and now[1] < inc[1] and inc[0] + inc[1] - now[0] - now[1] >= WAVE * MARGIN:
            cand = ((inc[0] + inc[1] - now[0] - now[1]) * 10 ** 6 // -nb, nb, str(key), key)
            if best is None or cand[:3] > best[:3]:
                best = cand
    stats = dict(tried=len(keys), shortlisted=min(64, len(short)))
    if best is None:
        return pid, wave, None, stats
    r = fit_key(best[3], G['fitrows'][wave], y, root)
    if r is None:
        return pid, wave, None, stats
    return pid, wave, dict(key=best[3], cells=[(sp, rr) for sp, m, rr in r['cells']], fc=r['fc'],
                           nroles=r['nroles'], spellings=r['spellings']), stats


def run_arm(name, cfg, D, log):
    t0 = time.monotonic_ns()
    rows = D['rows'](cfg.get('broken', False))
    n = len(rows)
    universe = (1 << n) - 1
    feats = D['feats']
    fmts = cfg['formats']
    index = {}
    for i, row in enumerate(rows):
        for fmt, pk in zip(FORMATS, row):
            if fmt in fmts:
                for f in feats[pk]:
                    index.setdefault(f, []).append(i)

    def mask_of(f):
        m = 0
        for i in index.get(f, ()):
            m |= 1 << i
        return m

    fields = {}
    for fmt in fmts:
        for f in D['inputs'][fmt]:
            m = mask_of(f)
            if m and m != universe:
                fields[f] = [(0, universe & ~m), (1, m)]
    y = {(fmt, t): mask_of(t) for fmt in fmts for t in D['targets'][fmt]}
    P = D['positions']
    bits = lambda lst: sum(1 << i for i in lst)
    disc = bits(P['disc'])
    waves = [bits(w) for w in P['waves']]
    halves = [[bits(w[:WAVE // 2]), bits(w[WAVE // 2:])] for w in P['waves']]
    fitrows, acc = [], disc
    for w in waves:
        acc |= w
        fitrows.append(acc)
    problems = []
    for fmt in fmts:
        for t in D['targets'][fmt]:
            for mask in cfg['masks'](fmt):
                problems.append(dict(target=(fmt, t), mask=frozenset(mask),
                                     root=smooth(*counts(disc, y[(fmt, t)]), UNIFORM)))
    eligible = [[f for f in fields if f[0] in p['mask']] for p in problems]
    role_meta = {}
    policy = cfg.get('roles', 'all')

    def role_ok(f, prob):
        m = role_meta[f]
        return (policy != 'none' and m['leaves'] <= prob['mask'] and
                not (policy == 'one' and m['depth'] > 1))

    G.clear()
    G.update(fields=fields, universe=universe, y=y, disc=disc, halves=halves, fitrows=fitrows,
             problems=problems, eligible=eligible, unmerged=cfg.get('unmerged', False),
             role_ok=role_ok, role_fields=[], parts=[[(universe, p['root'])] for p in problems])
    chains = [[] for _ in problems]
    published = []
    tried = shortlisted = 0
    for wave in range(3):
        G['role_fields'] = sorted(role_meta)
        with Pool(8) as pool:
            out = pool.map(solve, [(pid, wave) for pid in range(len(problems))], chunksize=2)
        for pid, _, rule, st in out:
            tried += st['tried']
            shortlisted += st['shortlisted']
            if rule is None:
                continue
            depth, leaves = 1, set()
            for f in rule['key']:
                if f in role_meta:
                    depth = max(depth, role_meta[f]['depth'] + 1)
                    leaves |= role_meta[f]['leaves']
                else:
                    leaves.add(f[0])
            rule.update(depth=depth, leaves=frozenset(leaves), pid=pid, wave=wave,
                        lut=dict(rule['cells']))
            chains[pid].append(rule)
            published.append(rule)
            covered, newpart, vals = 0, [], {}
            for sp, m in cells_of(rule['key'], universe):
                if sp in rule['lut']:
                    r = rule['lut'][sp]
                    newpart.append((m, rule['fc'][r]))
                    vals[r] = vals.get(r, 0) | m
                    covered |= m
            G['parts'][pid] = newpart + [(m & ~covered, q) for m, q in G['parts'][pid] if m & ~covered]
            fid = ('R', pid, wave)
            if len(vals) > 1 and policy != 'none' and not (policy == 'one' and depth > 1):
                fields[fid] = sorted(vals.items())
                role_meta[fid] = dict(depth=depth, leaves=rule['leaves'])
        log(f'{name}: wave {wave + 1}: {sum(1 for r in published if r["wave"] == wave)} published, '
            f'{len(role_meta)} readable roles')
    consumers = {}
    for rule in published:
        for f in rule['key']:
            if f in role_meta:
                consumers.setdefault(f, set()).add(problems[rule['pid']]['target'][0])
    return dict(name=name, problems=problems, chains=chains, published=published, role_meta=role_meta,
                roots={(p['target'], p['mask']): p['root'] for p in problems},
                parts=G['parts'], rowsn=n,
                fit_ms=(time.monotonic_ns() - t0) // 10 ** 6, tried=tried, shortlisted=shortlisted,
                shared={f for f, c in consumers.items() if len(c) > 1},
                bytes=sum(rule_bytes(r) for r in published))


# ================================================================ prediction (per query, fresh state)
def spelling(rule, comp, vals):
    sp = []
    for f in rule['key']:
        if isinstance(f, tuple):
            if f not in vals:
                return None
            sp.append(vals[f])
        else:
            if f[0] not in comp:
                return None
            sp.append(1 if f in comp[f[0]] else 0)
    return tuple(sp)


def predict(model, comp, mask, cut=(), cut_roles=frozenset()):
    """comp maps each VISIBLE format to its packet's feature set. Hidden formats are absent."""
    assert set(comp) == set(mask)
    vals = {}
    for rule in model['published']:
        fid = ('R', rule['pid'], rule['wave'])
        if fid in model['role_meta'] and rule['leaves'] <= mask and rule['depth'] not in cut \
                and fid not in cut_roles:
            sp = spelling(rule, comp, vals)
            if sp is not None and sp in rule['lut']:
                vals[fid] = rule['lut'][sp]
    out = {}
    for pid, prob in enumerate(model['problems']):
        if prob['mask'] != mask:
            continue
        q, route = prob['root'], None
        for rule in reversed(model['chains'][pid]):
            sp = spelling(rule, comp, vals)
            if sp is not None and sp in rule['lut']:
                q, route = rule['fc'][rule['lut'][sp]], rule
                break
        out[prob['target']] = (q, route)
    return out


def route_info(model, route):
    """Leaves, depth and role fields used along a route's dependency tree."""
    if route is None:
        return 0, frozenset(), frozenset()
    used = set()
    stack = [f for f in route['key'] if isinstance(f, tuple)]
    while stack:
        f = stack.pop()
        if f in used:
            continue
        used.add(f)
        rule = next(r for r in model['chains'][f[1]] if r['wave'] == f[2])
        stack += [g for g in rule['key'] if isinstance(g, tuple)]
    return route['depth'], route['leaves'], frozenset(used)


# ================================================================ scoring
MEMO = {}


def U(model, target_fmt, comp, ytrue, mask, key=None, **kw):
    """Sum over the format's target tests of Brier(root) - Brier(forecast), and routes."""
    mk = (model['name'], key, mask, str(sorted(kw.items())))
    if key is not None and mk in MEMO:
        preds = MEMO[mk]
    else:
        preds = predict(model, comp, mask, **kw)
        if key is not None:
            MEMO[mk] = preds
    tot, routes = 0, []
    for (fmt, t), (q, route) in preds.items():
        if fmt != target_fmt:
            continue
        yv = 1 if t in ytrue else 0
        tot += loss(model['roots'][((fmt, t), mask)], yv) - loss(q, yv)
        routes.append((route, q))
    return tot, routes


def main():
    tape, out = sys.argv[1:3]
    os.makedirs(out, exist_ok=True)
    t_start = time.monotonic_ns()
    logf = open(os.path.join(out, 'progress.log'), 'a')

    def log(msg):
        line = f'[{(time.monotonic_ns() - t_start) // 10 ** 9}s] {msg}'
        print(line, flush=True)
        logf.write(line + '\n')
        logf.flush()

    idx = {s: json.load(open(os.path.join(tape, f'{s}.json'))) for s in ('train', 'test')}
    stats, digest = {}, {}
    for s in ('train', 'test'):
        cache = os.path.join(out, f'stats-{s}.json')
        if os.path.exists(cache):
            st = json.load(open(cache))
        else:
            with Pool(8) as pool:
                st = pool.map(clip_stats, [(os.path.join(tape, f'{s}.bin'), i) for i in range(len(idx[s]['clips']))],
                              chunksize=4)
            json.dump(st, open(cache, 'w'))
        for c, (sv, dg) in zip(idx[s]['clips'], st):
            stats[c['id']] = sv
            digest.setdefault(dg, []).append((s, c['id']))
        log(f'sensor statistics: {s} {len(st)} clips')
    # exact duplicate screen on decoded frames: drop later-split copies
    dup = {cid for v in digest.values() if len(v) > 1 for (s, cid) in v[1:]}
    train = [c for c in idx['train']['clips'] if c['id'] not in dup and c['av']]
    test = [c for c in idx['test']['clips'] if c['id'] not in dup and len(c['av']) >= 3]
    train.sort(key=lambda c: h('169|' + c['id']))
    test.sort(key=lambda c: h('169-test|' + c['id']))
    first, waves_c = train[:FIRST], [train[FIRST + k * WAVE:FIRST + (k + 1) * WAVE] for k in range(3)]
    disc_c = train[FIRST + 3 * WAVE:]
    log(f'train {len(train)} (first {len(first)}, discovery {len(disc_c)}, waves 3x{WAVE}); '
        f'test {len(test)}; exact duplicates removed {len(dup)}')
    # thresholds on the first block (quartiles), one target per statistic
    names = sorted(stats[train[0]['id']])
    feats = {}
    thr = {}
    for nm in names:
        col = sorted(stats[c['id']][nm] for c in first)
        thr[nm] = sorted({col[len(col) // 4], col[len(col) // 2], col[3 * len(col) // 4]})
    for cid, sv in stats.items():
        fi = {f'{nm}>={t}' for nm in names for t in thr[nm] if sv[nm] >= t}
        feats['I:' + cid] = {f for f in fi if f[0] == 'I'}
        feats['S:' + cid] = {f for f in fi if f[0] == 'S'}
    caps = {}
    for c in train:
        caps['T:' + c['id']] = c['av'][0]
    for c in test:
        for k in range(3):
            caps[f'T:{c["id"]}:{k}'] = c['av'][k]
    for k, v in caps.items():
        feats[k] = ngrams(v)
    # text dictionary from the first block by document support
    sup = {}
    for c in first:
        for g in feats['T:' + c['id']]:
            sup[g] = sup.get(g, 0) + 1
    tdict = sorted((g for g, s in sup.items() if 3 <= s <= 7 * FIRST // 8), key=lambda g: (-sup[g], g))[:4096]
    tset = set(tdict)
    for k in caps:
        feats[k] &= tset
    inputs = {'T': tdict,
              'I': sorted({f'{nm}>={t}' for nm in names if nm[0] == 'I' for t in thr[nm]}),
              'S': sorted({f'{nm}>={t}' for nm in names if nm[0] == 'S' for t in thr[nm]})}
    # 64 balanced targets per format from the first block
    targets = {}
    for fmt in FORMATS:
        pk = (lambda c: 'T:' + c['id']) if fmt == 'T' else (lambda c, fmt=fmt: f'{fmt}:{c["id"]}')
        cols = {}
        for f in inputs[fmt]:
            col = sum(1 << i for i, c in enumerate(first) if f in feats[pk(c)])
            cnt = col.bit_count()
            if FIRST // 8 <= cnt <= 7 * FIRST // 8:
                cols[f] = (col, cnt)
        chosen, seen_cols, seen_stat = [], set(), set()
        full = (1 << FIRST) - 1
        for f in sorted(cols, key=lambda f: (abs(2 * cols[f][1] - FIRST), f)):
            col = cols[f][0]
            if col in seen_cols or (full & ~col) in seen_cols:
                continue
            if fmt == 'T':
                b = bytes.fromhex(f[2:])
                if any(b in bytes.fromhex(g[2:]) or bytes.fromhex(g[2:]) in b for g in chosen):
                    continue
            else:
                stat = f.split('>=')[0]
                if stat in seen_stat:
                    continue
                seen_stat.add(stat)
            chosen.append(f)
            seen_cols.add(col)
            if len(chosen) == NT:
                break
        targets[fmt] = chosen
        log(f'targets {fmt}: {len(chosen)} (examples: {", ".join(show(f) for f in chosen[:4])})')
    rowsets = {'first': first, 'disc': disc_c, 'waves': waves_c}
    order = disc_c + [c for w in waves_c for c in w]
    positions = dict(disc=list(range(len(disc_c))),
                     waves=[list(range(len(disc_c) + k * WAVE, len(disc_c) + (k + 1) * WAVE)) for k in range(3)])

    def rows(broken):
        r = [('T:' + c['id'], 'I:' + c['id'], 'S:' + c['id']) for c in order]
        if not broken:
            return r
        out_r = []
        for block in [positions['disc']] + positions['waves']:
            ids = [order[i]['id'] for i in block]
            k1 = 1 + len(ids) // 3
            k2 = 1 + 2 * len(ids) // 3
            for j, i in enumerate(block):
                out_r.append(('T:' + ids[j], 'I:' + ids[(j + k1) % len(ids)], 'S:' + ids[(j + k2) % len(ids)]))
        return out_r

    D = dict(rows=rows, feats=feats, inputs=inputs, targets=targets, positions=positions)
    two = lambda fmt: [set(FORMATS) - {fmt}] + [{g} for g in FORMATS if g != fmt]
    arms = {
        'full': dict(formats=FORMATS, masks=two),
        'flat': dict(formats=FORMATS, masks=two, roles='none'),
        'one': dict(formats=FORMATS, masks=two, roles='one'),
        'unmerged': dict(formats=FORMATS, masks=two, unmerged=True),
        'broken': dict(formats=FORMATS, masks=two, broken=True),
        'pair_TI': dict(formats=('T', 'I'), masks=lambda f: [{'TI'.replace(f, '')}]),
        'pair_TS': dict(formats=('T', 'S'), masks=lambda f: [{'TS'.replace(f, '')}]),
        'pair_IS': dict(formats=('I', 'S'), masks=lambda f: [{'IS'.replace(f, '')}]),
    }
    models = {}
    for name, cfg in arms.items():
        models[name] = run_arm(name, cfg, D, log)
        log(f'{name}: fitted in {models[name]["fit_ms"] // 1000}s, {len(models[name]["published"])} maps, '
            f'{models[name]["bytes"]} charged bytes')

    # ------------------------------------------------ integrity: per-query path equals training partition
    full = models['full']
    bad = checked = 0
    rws = rows(False)
    for i in range(0, len(rws), max(1, len(rws) // 48)):
        for mask in [frozenset(m) for m in ({'I', 'S'}, {'T', 'S'}, {'T', 'I'}, {'T'}, {'I'}, {'S'})]:
            comp = {f: feats[rws[i][FORMATS.index(f)]] for f in mask}
            pr = predict(full, comp, mask)
            for pid, p in enumerate(full['problems']):
                if p['mask'] != mask:
                    continue
                qp = next(q for m, q in full['parts'][pid] if (m >> i) & 1)
                checked += 1
                bad += pr[p['target']][0] != qp
    log(f'integrity: {checked} training forecasts rechecked per query, {bad} mismatches')
    if bad:
        raise SystemExit('integrity failure')
    pairs = [(test[2 * k], test[2 * k + 1]) for k in range(len(test) // 2)]
    log(f'blind pairs: {len(pairs)}')

    # ------------------------------------------------ blind matching
    def comp_of(**pk):
        return {fmt: feats[p] for fmt, p in pk.items()}

    def score_model(model, kw=None, pair_models=None):
        kw = kw or {}
        res = []
        for a, b in pairs:
            per = []
            for owner in (a, b):
                for k in range(3):
                    T = f'T:{owner["id"]}:{k}'
                    J = {}
                    info = {}
                    for ic in (a, b):
                        for sc in (a, b):
                            I, S = 'I:' + ic['id'], 'S:' + sc['id']
                            if pair_models:
                                tot = 0
                                for tf, vis in (('T', {'I': I, 'S': S}), ('I', {'T': T, 'S': S}), ('S', {'T': T, 'I': I})):
                                    ytrue = feats[{'T': T, 'I': I, 'S': S}[tf]]
                                    q = None
                                    for vf, pkt in vis.items():
                                        m = pair_models[''.join(sorted(tf + vf, key='TIS'.index))]
                                        mk = (m['name'], (pkt,), frozenset(vf), '[]')
                                        if mk not in MEMO:
                                            MEMO[mk] = predict(m, {vf: feats[pkt]}, frozenset(vf))
                                        pr = MEMO[mk]
                                        q = {t: v[0] for (f2, t), v in pr.items() if f2 == tf} if q is None else \
                                            {t: mix(q[t], v[0]) for (f2, t), v in pr.items() if f2 == tf}
                                    for t, qq in q.items():
                                        yv = 1 if t in ytrue else 0
                                        tot += loss(UNIFORM_ROOT[tf][t], yv) - loss(qq, yv)
                                J[(ic['id'], sc['id'])] = tot
                                continue
                            u1, r1 = U(model, 'T', comp_of(I=I, S=S), feats[T], frozenset('IS'), key=(I, S), **kw)
                            u2, r2 = U(model, 'I', comp_of(T=T, S=S), feats[I], frozenset('TS'), key=(T, S), **kw)
                            u3, r3 = U(model, 'S', comp_of(T=T, I=I), feats[S], frozenset('TI'), key=(T, I), **kw)
                            J[(ic['id'], sc['id'])] = u1 + u2 + u3
                            info[(ic['id'], sc['id'])] = r1 + r2 + r3
                    true = (owner['id'], owner['id'])
                    best = max(J.values())
                    exact = J[true] == best and sum(1 for v in J.values() if v == best) == 1
                    other = b if owner is a else a
                    img_ok = max(J[(owner['id'], s)] for s in (a['id'], b['id'])) > \
                        max(J[(other['id'], s)] for s in (a['id'], b['id']))
                    snd_ok = max(J[(i, owner['id'])] for i in (a['id'], b['id'])) > \
                        max(J[(i, other['id'])] for i in (a['id'], b['id']))
                    per.append(dict(exact=exact, img=img_ok, snd=snd_ok, J=J, true=true, info=info.get(true)))
            res.append(per)
        return res

    # roots for the pair rival (equal-weight average of two pair graphs uses each graph's own roots)
    global UNIFORM_ROOT
    UNIFORM_ROOT = {fmt: {} for fmt in FORMATS}
    for fmt in FORMATS:
        for p in full['problems']:
            if p['target'][0] == fmt and p['mask'] == frozenset(FORMATS) - {fmt}:
                UNIFORM_ROOT[fmt][p['target'][1]] = p['root']

    scores = {}
    for name in ('full', 'flat', 'one', 'unmerged', 'broken'):
        scores[name] = score_model(models[name])
        log(f'scored {name}')
    scores['pairs'] = score_model(None, pair_models={'TI': models['pair_TI'], 'TS': models['pair_TS'],
                                                     'IS': models['pair_IS']})
    log('scored pairs')
    for cname, kw in (('cut1', dict(cut=(1,))), ('cut2', dict(cut=(2,))), ('cut_both', dict(cut=(1, 2))),
                      ('cut_shared', dict(cut_roles=frozenset(full['shared'])))):
        scores[cname] = score_model(full, kw)
        log(f'scored {cname}')

    # ------------------------------------------------ missing-input refits (score remaining directions)
    for miss in FORMATS:
        keep = tuple(f for f in FORMATS if f != miss)
        m = run_arm('no_' + miss, dict(formats=keep, masks=lambda f, keep=keep: [set(keep) - {f}]), D, log)
        models['no_' + miss] = m
        res = []
        for a, b in pairs:
            per = []
            for owner in (a, b):
                for k in range(3):
                    T = f'T:{owner["id"]}:{k}'
                    J = {}
                    for ic in (a, b):
                        for sc in (a, b):
                            pk = {'T': T, 'I': 'I:' + ic['id'], 'S': 'S:' + sc['id']}
                            tot = 0
                            for tf in keep:
                                vf = [f for f in keep if f != tf][0]
                                tot += U(m, tf, {vf: feats[pk[vf]]}, feats[pk[tf]], frozenset(vf), key=(pk[vf],))[0]
                            J[(ic['id'], sc['id'])] = tot
                    true = (owner['id'], owner['id'])
                    other = b if owner is a else a
                    if miss == 'T':
                        best = max(J.values())
                        # same choice for both captions: diagonal pairs only are informative
                        exact = J[true] == best and sum(1 for v in J.values() if v == best) == 1
                        per.append(dict(exact2=2 if exact else 0))
                    else:
                        slot = 'S' if miss == 'I' else 'I'
                        if slot == 'S':
                            ok = J[(owner['id'], owner['id'])] > J[(owner['id'], other['id'])]
                        else:
                            ok = J[(owner['id'], owner['id'])] > J[(other['id'], owner['id'])]
                        per.append(dict(exact2=1 if ok else 0))
            res.append(per)
        scores['no_' + miss] = res
        log(f'scored no_{miss}')

    # ------------------------------------------------ single-visible diagnostics on the full graph
    gains = {fmt: [] for fmt in FORMATS}
    lift = {fmt: [] for fmt in FORMATS}
    for a, b in pairs:
        pg = {fmt: 0 for fmt in FORMATS}
        pl = {fmt: 0 for fmt in FORMATS}
        for owner in (a, b):
            for k in range(3):
                pk = {'T': f'T:{owner["id"]}:{k}', 'I': 'I:' + owner['id'], 'S': 'S:' + owner['id']}
                for tf in FORMATS:
                    vis = [f for f in FORMATS if f != tf]
                    both = U(full, tf, {f: feats[pk[f]] for f in vis}, feats[pk[tf]], frozenset(vis), key=tuple(pk[f] for f in vis))[0]
                    pg[tf] += both
                    for z in vis:
                        rem = [f for f in vis if f != z][0]
                        single = U(full, tf, {rem: feats[pk[rem]]}, feats[pk[tf]], frozenset(rem), key=(pk[rem],))[0]
                        pl[z] += both - single
        for fmt in FORMATS:
            gains[fmt].append(pg[fmt])
            lift[fmt].append(pl[fmt])
    log('diagnostics done')

    # ------------------------------------------------ aggregate, bootstrap, verdicts
    def pair_acc(res, keyname='exact'):
        if keyname == 'exact2':
            return [sum(q['exact2'] for q in per) * 10 ** 6 // (2 * len(per)) for per in res]
        return [sum(1 for q in per if q[keyname]) * 10 ** 6 // len(per) for per in res]

    rng = random.Random(169)
    draws = [[rng.randrange(len(pairs)) for _ in pairs] for _ in range(20000)]

    def lower(vals):  # 0.25% one-sided lower endpoint of the mean (micro units)
        means = sorted(sum(vals[i] for i in d) // len(d) for d in draws)
        return means[49], means[499], means[19499]

    acc = {name: pair_acc(res) for name, res in scores.items() if not name.startswith('no_')}
    for name in ('no_T', 'no_I', 'no_S'):
        acc[name] = pair_acc(scores[name], 'exact2')
    slot = {name: (pair_acc(scores[name], 'img'), pair_acc(scores[name], 'snd'))
            for name in scores if not name.startswith('no_')}
    mean = lambda v: sum(v) // len(v)
    fa = acc['full']
    comp = {}
    for rival in ('flat', 'one', 'broken', 'pairs', 'cut1', 'cut2', 'cut_both', 'cut_shared', 'unmerged',
                  'no_T', 'no_I', 'no_S'):
        diff = [x - y for x, y in zip(fa, acc[rival])]
        lo = lower(diff)
        comp[rival] = dict(diff=mean(diff), lower=lo[0], ci=(lo[1], lo[2]))
    # traces on correct full queries
    correct = verified = shared_use = 0
    for per in scores['full']:
        for q in per:
            if not q['exact']:
                continue
            correct += 1
            ok = sh = False
            for route, qv in q['info']:
                d, leaves, used = route_info(full, route)
                if d >= 3 and len(leaves) >= 2:
                    ok = True
                if used & full['shared']:
                    sh = True
            verified += ok
            shared_use += sh
    full_lo = lower(fa)
    g_lo = {fmt: lower(gains[fmt])[0] for fmt in FORMATS}
    l_lo = {fmt: lower(lift[fmt])[0] for fmt in FORMATS}
    grounding = (len(pairs) >= 80 and mean(fa) >= 600000 and full_lo[0] > 500000 and
                 all(mean(gains[f]) > 0 and g_lo[f] > 0 for f in FORMATS) and
                 all(mean(lift[f]) > 0 and l_lo[f] > 0 for f in FORMATS))
    compounding = (grounding and all(comp[r]['diff'] >= 50000 and comp[r]['lower'] > 0
                                     for r in ('flat', 'one', 'broken', 'pairs', 'cut1', 'cut2')) and
                   2 * verified >= correct and correct > 0)
    sharing = (grounding and correct > 0 and 4 * shared_use >= correct and comp['cut_shared']['diff'] >= 30000
               and comp['cut_shared']['lower'] > 0)
    pooling = (models['full']['bytes'] * 10 <= models['unmerged']['bytes'] * 9 and
               mean(fa) + 10000 >= mean(acc['unmerged'])) or (mean(fa) >= mean(acc['unmerged']) + 50000)
    pct = lambda v: f'{v / 10000:.2f}'
    metrics = dict(
        pairs=len(pairs), train=len(train), discovery=len(disc_c), test_clips=len(test), duplicates=len(dup),
        targets={f: [show(t) for t in targets[f]] for f in FORMATS},
        accuracy={k: [mean(v), len(v)] for k, v in acc.items()},
        slots={k: [mean(v[0]), mean(v[1])] for k, v in slot.items()},
        full_bounds=list(full_lo), comparisons=comp,
        gains={f: [mean(gains[f]), g_lo[f]] for f in FORMATS},
        lift={f: [mean(lift[f]), l_lo[f]] for f in FORMATS},
        correct=correct, verified_two_promotions=verified, shared_use=shared_use,
        models={k: dict(maps=len(m['published']), bytes=m['bytes'], fit_ms=m['fit_ms'], tried=m['tried'],
                        roles=len(m['role_meta']), depth=max([r['depth'] for r in m['published']] or [0]),
                        depth_hist={d: sum(1 for r in m['published'] if r['depth'] == d) for d in range(1, 5)},
                        shared=len(m['shared']))
                for k, m in models.items()},
        verdicts=dict(grounding=grounding, compounding=compounding, sharing=sharing, pooling=pooling,
                      noise='not tested (stage 2)', walk='not tested (stage 2)'),
        elapsed_s=(time.monotonic_ns() - t_start) // 10 ** 9)
    json.dump(metrics, open(os.path.join(out, 'metrics.json'), 'w'), indent=1, sort_keys=True, default=str)
    log('done')


if __name__ == '__main__':
    main()
