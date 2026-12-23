"""Task 1: disc (MW stars CylSpline) grid extent vs the square feature at the grid edge, t = 0 (snapshot 768)."""
import sys
sys.path.insert(0, '.')
import numpy as np
import evpot_bfe as eb
import evpot_truth as et
import nemo_stream as ns

K = 768
ranges, _ = et.comps()
cen = np.load(et.OUT + '/centres_dense.npz')
t, xv, m = ns.snapshot(et.EVOL, K, ns.index(et.EVOL))
a, b = ranges['mw_stars']
x = xv[a:b, :3] - cen['mw'][K, :3]
R, z = np.hypot(x[:, 0], x[:, 1]), np.abs(x[:, 2])
out = (R > 33) | (z > 33)
print('MW stars outside |R|, |z| < 33 kpc: %d of %d, mass fraction %.2e; max R %.0f, max |z| %.0f kpc' %
      (out.sum(), b - a, m[a:b][out].sum() / m[a:b].sum(), R.max(), z.max()))
base = dict(eb.CONFIGS['v21']['mw_stars'])
eb.slice_variants('v21', K, {
    'cyl100': {'mw_stars': dict(base, gridSizeR=30, gridSizez=30, Rmax=100., zmax=100.)},
    'cyl300': {'mw_stars': dict(base, gridSizeR=35, gridSizez=35, Rmax=300., zmax=300.)}})
