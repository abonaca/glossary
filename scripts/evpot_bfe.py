"""
Time-evolving basis-function-expansion (BFE) potentials of run A (see evpot_truth.py for the ground truth).

A configuration (CONFIGS) lists components; each expands a set of particles about a moving centre (MW, LMC or Sgr,
from evpot_truth's dense centres) with an Agama Multipole or CylSpline. For every chosen snapshot k the particles
are taken into the centre's frame (positions minus the centre) and expanded -> OUT/bfe/<config>/<sample>/<comp>/
kKKK.ini. assemble() writes one INI with an Evolving potential per component (Timestamps = the snapshots used,
linear interpolation in time) displaced by the component's centre track (Agama 'center' modifier: Hermite spline
through positions and velocities). Everything is in the simulation's inertial frame.

sample: 'all' particles, or 'even' / 'odd' halves (masses doubled): the two halves' difference measures the
particle noise of the expansion itself.

    import evpot_bfe as eb
    eb.build('v21', k)                          # obshpc array job over snapshots (obs/evpot_bfe.sbatch)
    pot = eb.potential('v21', ks)               # Agama potential using the expansions of snapshots ks
    eb.evaluate('v21', ks, kev)                 # errors at the test points of snapshots kev vs reference forces
"""
import json
import os
import numpy as np
import agama
import nemo_stream as ns
import evpot_truth as et

OUT = os.path.join(et.OUT, 'bfe')
LOCAL = os.path.join(et.LOCAL, 'bfe')

# Baseline 'v21': as V21's evolving potentials / the literature (l, m <= 4), plus a live disc and Sgr. Radial (and
# R, z) grid extents chosen by Agama from each component's particles at each snapshot: a fixed grid extending far
# beyond the particles (e.g. Sgr 0.02-1000 kpc when its particles span 0.03-39 kpc) made half-sample expansions
# unstable (NaN coefficients, or a potential of -1e186 without an error).
CONFIGS = {
    'v21': dict(
        mw_halo=dict(particles=('mw_halo',), centre='mw', type='Multipole', lmax=4, gridSizeR=25),
        mw_stars=dict(particles=('mw_stars',), centre='mw', type='CylSpline', mmax=4, gridSizeR=20, gridSizez=20),
        lmc=dict(particles=('lmc',), centre='lmc', type='Multipole', lmax=4, gridSizeR=25),
        sgr=dict(particles=('sgr_stars', 'sgr_halo'), centre='sgr', type='Multipole', lmax=4, gridSizeR=25)),
}
SAMPLES = dict(all=(slice(None), 1.), even=(slice(0, None, 2), 2.), odd=(slice(1, None, 2), 2.))


def _dir(config, sample, comp):
    return os.path.join(OUT, config, sample, comp)


def build(config, k, samples=('all', 'even', 'odd')):
    """Expansions of every component of config at snapshot k, for each sample."""
    ranges, _ = et.comps()
    cen = np.load(os.path.join(et.OUT, 'centres_dense.npz'))
    idx = ns.index(et.EVOL)
    t, xv, m = ns.snapshot(et.EVOL, k, idx)
    if abs(t - cen['times'][k]) > 1e-6:
        raise RuntimeError('snapshot %d time %g vs centres %g' % (k, t, cen['times'][k]))
    for comp, spec in CONFIGS[config].items():
        sel = np.concatenate([np.arange(*ranges[p]) for p in spec['particles']])
        x = xv[sel, :3] - cen[spec['centre']][k, :3]
        mm = m[sel]
        pars = {key: v for key, v in spec.items() if key not in ('particles', 'centre')}
        r = np.linalg.norm(x, axis=1)
        probe = np.outer(np.percentile(r, [10, 50, 90]), [1., 0., 0.])
        phi = {}
        for s in samples:
            sl, fac = SAMPLES[s]
            d = _dir(config, s, comp)
            os.makedirs(d, exist_ok=True)
            f = os.path.join(d, 'k%03d.ini' % k)
            agama.Potential(particles=(x[sl], mm[sl] * fac), symmetry='n', **pars).export(f)
            # sanity: the exported expansion must load and agree with the others near the particles
            phi[s] = agama.Potential(f).potential(probe)
            if not np.all(np.isfinite(phi[s])) or np.max(np.abs(phi[s] / phi[samples[0]] - 1)) > 0.05:
                raise RuntimeError('%s %s %s snapshot %d: potential at the 10/50/90%% radii %s vs %s' %
                                   (config, comp, s, k, phi[s], phi[samples[0]]))
    print('%s snapshot %d (t = %.5f) done' % (config, k, t), flush=True)


def _roots():
    """(bfe directory, ground-truth directory): obshpc paths if present, else the local copies."""
    return (OUT, et.OUT) if os.path.isdir(et.OUT) else (LOCAL, et.LOCAL)


def assemble(config, ks, sample='all', interp=True):
    """INI file of the evolving potential of config from the expansions of snapshots ks, each component an Evolving
    potential (linear interpolation in time, or nearest snapshot) displaced along its centre track. Returns its path."""
    bfe, truth = _roots()
    cen = np.load(os.path.join(truth, 'centres_dense.npz'))
    ks, t = np.sort(np.asarray(ks)), cen['times']
    f = os.path.join(bfe, config, '%s_%s_k%d-%d_n%d%s.ini' % (config, sample, ks[0], ks[-1], len(ks),
                                                               '' if interp else '_nearest'))
    lines = []
    for comp, spec in CONFIGS[config].items():
        ctab = os.path.join(bfe, config, 'centre_%s.txt' % spec['centre'])
        if not os.path.exists(ctab):
            np.savetxt(ctab, np.column_stack((t, cen[spec['centre']])), fmt='%.10g')
        lines += ['[Potential %s]' % comp, 'type=Evolving', 'interpLinear=%s' % ('true' if interp else 'false'),
                  'center=%s' % ctab, 'Timestamps']
        lines += ['%.10f %s' % (t[k], os.path.join(bfe, config, sample, comp, 'k%03d.ini' % k)) for k in ks]
        lines.append('')
    open(f, 'w').write('\n'.join(lines))
    return f


def potential(config, ks, sample='all', interp=True):
    return agama.Potential(assemble(config, ks, sample, interp))


def evaluate(config, ks, kev, interp=True, samples=('all', 'even', 'odd')):
    """Accelerations of the evolving models (expansions at snapshots ks, from each particle sample) and of the
    reference (all, even, odd) at the test points of snapshots kev. Returns dict of (len(kev), npoints, 3) arrays
    model_<sample>, ref_<sample>, plus group and k."""
    _, truth = _roots()
    pots = {s: potential(config, ks, s, interp) for s in samples}
    out = {key: [] for key in ['model_' + s for s in samples] + ['ref_all', 'ref_even', 'ref_odd']}
    for k in kev:
        r = np.load(os.path.join(truth, 'forces', 'snap%03d.npz' % k))
        for s in samples:
            out['model_' + s].append(pots[s].force(r['pos'], t=float(r['time'])))
        for s in ('all', 'even', 'odd'):
            out['ref_' + s].append(r['acc_' + s])
        group = r['group']
    out = {key: np.array(v) for key, v in out.items()}
    out.update(group=group, k=np.asarray(kev))
    return out


def errors(res):
    """Per test point, relative to |a_ref|, as squared quantities averaged later:
    raw    |M_all - R_all|^2                         (model vs the particle forces it was built from)
    rnoise |R_even - R_odd|^2 / 4                    (particle noise of the full-sample reference)
    mnoise |M_even - M_odd|^2 / 4                    (particle noise of the full-sample model)
    bias   (|M_e - R_o|^2 + |M_o - R_e|^2) / 2 - |R_e - R_o|^2 / 2 - |M_e - M_o|^2 / 2
           (independent halves: the model's systematic error relative to the smooth field)
    The full-sample model's error relative to the smooth field is sqrt(bias + mnoise)."""
    n2 = np.sum(res['ref_all']**2, axis=-1)
    sq = lambda a, b: np.sum((res[a] - res[b])**2, axis=-1) / n2
    rr, mm = sq('ref_even', 'ref_odd'), sq('model_even', 'model_odd')
    return dict(raw=sq('model_all', 'ref_all'), rnoise=rr / 4, mnoise=mm / 4,
                bias=(sq('model_even', 'ref_odd') + sq('model_odd', 'ref_even')) / 2 - rr / 2 - mm / 2)


def summary(res, bins=(1, 2, 5, 10, 20, 50, 100, 300)):
    """rms of errors() (in %) per test group and radial bin of the MW points."""
    tp = et.test_points()
    e = errors(res)
    g = res['group']
    r_mw = np.linalg.norm(tp['mw'][1], axis=1)
    rows = []
    for name in ('mw', 'disc', 'lmc', 'sgr'):
        s = np.where(g == name)[0]
        if name == 'mw':
            rows += [('mw %g-%g kpc' % (a, b), s[(r_mw >= a) & (r_mw < b)]) for a, b in zip(bins[:-1], bins[1:])]
        else:
            rows.append((name, s))
    print('%-15s %9s %9s %9s %9s %11s' % ('test points', 'raw', 'ref noise', 'mod noise', 'bias', 'vs smooth'))
    out = {}
    for lab, sb in rows:
        v = {key: np.mean(x[:, sb]) for key, x in e.items()}
        tot = v['bias'] + v['mnoise']
        f = lambda x: 100 * np.sign(x) * np.sqrt(abs(x))
        print('%-15s %8.2f%% %8.2f%% %8.2f%% %8.2f%% %10.2f%%' % (lab, f(v['raw']), f(v['rnoise']), f(v['mnoise']),
                                                                f(v['bias']), f(tot)))
        out[lab] = v
    return out


def slice_eval(config, k, samples=('all', 'even', 'odd')):
    """Model accelerations (expansions of snapshot k only) on the slice grids of snapshot k -> next to the reference
    slices as <config>_snapKKK.npz."""
    _, truth = _roots()
    r = np.load(os.path.join(truth, 'slices', 'snap%03d.npz' % k))
    out = {}
    for s in samples:
        p = potential(config, [k], s)
        out['model_' + s] = p.force(r['pos'], t=float(r['time']))
        out['potmodel_' + s] = p.potential(r['pos'], t=float(r['time']))
    np.savez(os.path.join(truth, 'slices', '%s_snap%03d.npz' % (config, k)), **out)


def slice_variants(config, k, variants, samples=('all', 'even', 'odd')):
    """Test variants of config at snapshot k on the slice grids, without writing expansions: variants is a dict
    name -> {comp: spec} replacing those components' specs (other components are read from config's expansions of
    snapshot k). Each variant -> slices/<config>-<name>_snapKKK.npz, same keys as slice_eval, plus per-component
    accelerations comp_<comp>_<sample> of the replaced components."""
    import time
    ranges, _ = et.comps()
    _, truth = _roots()
    cen = np.load(os.path.join(truth, 'centres_dense.npz'))
    r = np.load(os.path.join(truth, 'slices', 'snap%03d.npz' % k))
    t, xv, m = ns.snapshot(et.EVOL, k, ns.index(et.EVOL))
    bfe, _ = _roots()
    base = {}
    for comp, spec in CONFIGS[config].items():
        rel = r['pos'] - cen[spec['centre']][k, :3]
        for s in samples:
            f = os.path.join(bfe, config, s, comp, 'k%03d.ini' % k)
            base[comp, s] = agama.Potential(f).force(rel)
    for name, over in variants.items():
        t0 = time.time()
        acc = {s: sum(base[c, s] for c in CONFIGS[config] if c not in over) for s in samples}
        extra = {}
        for comp, spec in over.items():
            sel = np.concatenate([np.arange(*ranges[p]) for p in spec['particles']])
            x = xv[sel, :3] - cen[spec['centre']][k, :3]
            rel = r['pos'] - cen[spec['centre']][k, :3]
            pars = {key: v for key, v in spec.items() if key not in ('particles', 'centre')}
            for s in samples:
                sl, fac = SAMPLES[s]
                a = agama.Potential(particles=(x[sl], m[sel][sl] * fac), symmetry='n', **pars).force(rel)
                acc[s] = acc[s] + a
                extra['comp_%s_%s' % (comp, s)] = a
        np.savez(os.path.join(truth, 'slices', '%s-%s_snap%03d.npz' % (config, name, k)),
                 **{'model_' + s: acc[s] for s in samples}, **extra)
        print('%s-%s snapshot %d: %.0f s' % (config, name, k, time.time() - t0), flush=True)
