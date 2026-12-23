"""Task 3: time behaviour of the baseline expansions ('v21'): spherical-harmonic moments of the Multipole components
at fixed radii over the whole run, and the accuracy of linear time interpolation at coarser snapshot spacings over
the last Gyr (snapshots 512-768), with the expansions' particle noise at the same test points for scale."""
import sys
sys.path.insert(0, '.')
import os
import numpy as np
import evpot_bfe as eb
import evpot_time as ev
import evpot_truth as et

D = os.path.join(et.OUT, 'time')
os.makedirs(D, exist_ok=True)
KS = np.arange(769)
RADII = dict(mw_halo=(2., 5., 10., 20., 50., 100.), lmc=(1., 2., 5., 10., 20.), sgr=(0.5, 1., 2., 5.))
PARTS = sys.argv[1:] or ['coefs', 'interp']           # e.g. python time_v21.py coefs
for comp, radii in (RADII.items() if 'coefs' in PARTS else ()):
    for s in ('all', 'even', 'odd'):
        c = ev.sh_coefs('v21', comp, KS, radii, sample=s)
        np.savez(os.path.join(D, 'shcoefs_v21_%s_%s.npz' % (comp, s)), k=KS, radii=radii, coefs=c)
        print('coefficients', comp, s, flush=True)

W = np.arange(512, 769)
if 'interp' not in PARTS:
    sys.exit()
res = ev.interp_test('v21', W, steps=(2, 4, 8, 16, 32))
np.savez(os.path.join(D, 'interp_v21.npz'), steps=list(res), group=res[2]['group'],
         **{'k_%d' % s: r['k'] for s, r in res.items()}, **{'rel_%d' % s: r['rel'] for s, r in res.items()})
noise = eb.errors(eb.evaluate('v21', W, W[::8]))
np.savez(os.path.join(D, 'noise_v21.npz'), k=W[::8], **noise)
print('done')
