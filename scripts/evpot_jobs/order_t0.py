"""Task 2: expansion order (lmax for the Multipoles, mmax for the disc CylSpline, all components together) vs the
noise and errors in the slice maps, t = 0 (snapshot 768; or the snapshot given as argument, e.g. 24 for run B with
EVPOT_RUN=B). Disc on the 100 kpc grid (task 1, disc_grid_t0.py)."""
import sys
sys.path.insert(0, '.')
import evpot_bfe as eb

K = int(sys.argv[1]) if len(sys.argv) > 1 else 768
cfg = eb.CONFIGS['v21']
V = {}
for n in (2, 4, 6, 8, 12):
    V['o%d' % n] = {c: dict(s, **({'mmax': n, 'gridSizeR': 30, 'gridSizez': 30, 'Rmax': 100., 'zmax': 100.}
                                  if s['type'] == 'CylSpline' else {'lmax': n}))
                    for c, s in cfg.items()}
eb.slice_variants('v21', K, V)
