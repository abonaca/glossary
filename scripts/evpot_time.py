"""
Time behaviour of the BFE potentials of run A (evpot_bfe): how the expansions change between the fine snapshots
(3.82 Myr) and how accurately they can be interpolated in time.

sh_coefs: spherical-harmonic moments Phi_lm(r) of one component's expansion at fixed radii in its own frame (centred
on its moving centre), per snapshot, by quadrature of the expansion's potential on spheres (independent of the
per-snapshot radial grids, which differ between snapshots). Real harmonics, orthonormal on the sphere.

interp_test: drop snapshots to a coarser spacing, interpolate (linear in time, as Agama's Evolving potential, centres
by their Hermite splines), and compare at the test points of the held-out snapshots with the expansion built at
those snapshots.

    import evpot_time as ev
    c = ev.sh_coefs('v21', 'mw_halo', ks, radii)       # (len(ks), len(radii), (lmax+1)^2)
    e = ev.interp_test('v21', ks, steps=(2, 4, 8))      # dict step -> per-test-point relative differences
"""
import os
import numpy as np
import agama
import evpot_bfe as eb
import evpot_truth as et

LMAX = 8


def _real_ylm(lmax, theta, phi):
    """Real orthonormal spherical harmonics, rows ordered (l, m) with m = -l..l, as Agama's Multipole tables."""
    try:
        from scipy.special import sph_harm_y
    except ImportError:                                   # scipy < 1.15
        from scipy.special import sph_harm
        sph_harm_y = lambda l, m, t, p: sph_harm(m, l, p, t)
    out = []
    for l in range(lmax + 1):
        for m in range(-l, l + 1):
            y = sph_harm_y(l, abs(m), theta, phi)
            out.append(np.sqrt(2) * (-1)**m * (y.imag if m < 0 else y.real) if m != 0 else y.real)
    return np.array(out)


def sh_coefs(config, comp, ks, radii, lmax=LMAX, sample='all'):
    """Phi_lm(r) of component comp of config at snapshots ks and radii [kpc], in the component's frame."""
    bfe, _ = eb._roots()
    nt, nphi = lmax + 4, 2 * lmax + 8
    x, w = np.polynomial.legendre.leggauss(nt)
    theta, phi = np.meshgrid(np.arccos(x), np.linspace(0, 2 * np.pi, nphi, endpoint=False), indexing='ij')
    wq = (w[:, None] * np.ones(nphi) * 2 * np.pi / nphi).ravel()
    Y = _real_ylm(lmax, theta.ravel(), phi.ravel())                            # (nlm, nq)
    n = np.column_stack((np.sin(theta) * np.cos(phi), np.sin(theta) * np.sin(phi), np.cos(theta))).reshape(-1, 3)
    pts = (np.asarray(radii)[:, None, None] * n[None]).reshape(-1, 3)
    out = np.empty((len(ks), len(radii), Y.shape[0]))
    for i, k in enumerate(ks):
        p = agama.Potential(os.path.join(bfe, config, sample, comp, 'k%03d.ini' % k))
        phi_q = p.potential(pts).reshape(len(radii), -1)
        out[i] = phi_q @ (Y * wq).T
    return out


def interp_test(config, ks, steps=(2, 4, 8, 16, 32), sample='all'):
    """For each step s: expansions only at every s-th snapshot of ks (sorted, contiguous), linear interpolation in
    time; at the test points of every held-out snapshot, |a_interp - a_snap| / |a_ref|. Returns dict s ->
    dict(k=held-out snapshots, rel=(nk, npoints), group=test-point groups)."""
    _, truth = eb._roots()
    ks = np.sort(np.asarray(ks))
    full = eb.potential(config, ks, sample)
    res = {}
    for s in steps:
        sub = ks[::s]
        held = np.setdiff1d(ks[(ks >= sub[0]) & (ks <= sub[-1])], sub)
        p = eb.potential(config, sub, sample)
        rel = []
        for k in held:
            r = np.load(os.path.join(truth, 'forces', 'snap%03d.npz' % k))
            t = float(r['time'])
            rel.append(np.linalg.norm(p.force(r['pos'], t=t) - full.force(r['pos'], t=t), axis=1) /
                       np.linalg.norm(r['acc_all'], axis=1))
            group = r['group']
        res[s] = dict(k=held, rel=np.array(rel), group=group)
        print('step %d (%.1f Myr): %d held-out snapshots' % (s, s * 3.82, len(held)), flush=True)
    return res
