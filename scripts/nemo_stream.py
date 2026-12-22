"""
Random access to the snapshots of a multi-snapshot NEMO binary file (as written by gyrfalcON) without s2s:
index() walks the item headers once, seeking past the data, and records where every snapshot's arrays are;
snapshot() then memory-maps them. A 138 GB file with 769 snapshots is indexed in seconds, and reading every
snapshot in turn costs one pass over the file instead of one s2s scan per snapshot.

NEMO binary items (filestruct): 2-byte magic (0x0992 single, 0x0b92 plural; little-endian on disk here), type
string, tag string (none for the set end ')'), for plural items int32 dimensions ending with 0, then the data.
Sets '(' ... ')' nest (SnapShot > Parameters, Particles).

    import nemo_stream as ns
    idx = ns.index(f)                         # cached in f + '.index.json' (rebuilt if the file changed)
    t, xv, m = ns.snapshot(f, k, idx)         # k-th snapshot: time, (N, 6) float32 memmap view, (N,) masses
"""
import json
import os
import numpy as np

SING, PLUR = 0x0992, 0x0b92
SIZES = dict(c=1, b=1, s=2, i=4, l=8, h=2, f=4, d=8)
DTYPES = dict(c='S1', b='u1', s='i2', i='i4', l='i8', h='i2', f='<f4', d='<f8')


def _cstr(fh):
    out = bytearray()
    while True:
        ch = fh.read(1)
        if not ch:
            raise EOFError
        if ch == b'\0':
            return out.decode()
        out += ch


def _scan(f):
    """Index of every snapshot: dict(time, nobj, fields={tag: [offset, type, shape]})."""
    snaps, stack, cur = [], [], None
    size = os.path.getsize(f)
    with open(f, 'rb') as fh:
        while fh.tell() < size:
            magic = int.from_bytes(fh.read(2), 'little')
            if magic not in (SING, PLUR):
                raise ValueError('bad NEMO magic %#x at byte %d' % (magic, fh.tell() - 2))
            typ = _cstr(fh)
            if typ == ')':
                tag = stack.pop()
                if tag == 'SnapShot':
                    snaps.append(cur)
                    cur = None
                continue
            tag = _cstr(fh)
            if typ == '(':
                stack.append(tag)
                if tag == 'SnapShot':
                    cur = dict(fields={})
                continue
            shape = []
            if magic == PLUR:
                while True:
                    d = int.from_bytes(fh.read(4), 'little')
                    if d == 0:
                        break
                    shape.append(d)
            n = int(np.prod(shape)) if shape else 1
            off = fh.tell()
            if cur is not None and typ in DTYPES:
                if tag == 'Time':
                    cur['time'] = float(np.frombuffer(fh.read(8), '<f8')[0]) if typ == 'd' else \
                        float(np.frombuffer(fh.read(4), '<f4')[0])
                    continue
                if tag == 'Nobj':
                    cur['nobj'] = int(np.frombuffer(fh.read(4), '<i4')[0])
                    continue
                cur['fields'][tag] = [off, typ, shape]
            fh.seek(off + n * SIZES[typ])
    return snaps


def index(f, cache=True):
    """Snapshot index of f, cached in f.index.json next to it (keyed by size and modification time)."""
    cf = f + '.index.json'
    st = os.stat(f)
    key = [st.st_size, st.st_mtime]
    if cache and os.path.exists(cf):
        c = json.load(open(cf))
        if c['key'] == key:
            return c['snaps']
    snaps = _scan(f)
    if cache:
        try:
            json.dump(dict(key=key, snaps=snaps), open(cf, 'w'))
        except OSError:
            pass
    return snaps


def field(f, entry, tag):
    """Memory-mapped array of item tag of one snapshot's index entry."""
    off, typ, shape = entry['fields'][tag]
    return np.memmap(f, dtype=DTYPES[typ], mode='r', offset=off, shape=tuple(shape))


def times(f, idx=None):
    return np.array([s['time'] for s in (idx or index(f))])


def snapshot(f, k, idx=None, rows=None):
    """Time, phase space (N, 6) and masses of the k-th snapshot; rows (slice or index array) selects particles.
    Returns float64 arrays copied out of the file (as agama.readSnapshot, so results match the s2s route exactly;
    rows=None reads the whole snapshot)."""
    e = (idx or index(f))[k]
    sel = slice(None) if rows is None else rows
    if 'PhaseSpace' in e['fields']:
        ps = field(f, e, 'PhaseSpace')
        xv = np.asarray(ps[sel], dtype=float).reshape(-1, 6)
    else:
        xv = np.hstack((np.asarray(field(f, e, 'Position')[sel], dtype=float),
                        np.asarray(field(f, e, 'Velocity')[sel], dtype=float)))
    m = np.asarray(field(f, e, 'Mass')[sel], dtype=float) if 'Mass' in e['fields'] else None
    return e['time'], xv, m
