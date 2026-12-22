"""
Softening and time steps of the live MW+LMC+Sgr runs (gyrfalcON eps=0.1, kernel=1, kmax=8, Nlev=3, fea=0.2).

Test points: R2 at t=-3, the particle set all tuning descends from. Every source snapshot below is a sample of the same
smooth MW, LMC and Sgr models (Sgr at size lam), placed as R2 (v21_ics.assemble_runs: model origins at the MW origin
and at V21's t=-3 LMC and Sgr centres), so the exact force of the smooth density at the test points is known
(model_acc).

Sources (SOURCES): R2 randomly subsampled to 1/4 and 1/2 (masses / f), R2 itself (1x, lam 1), and the new samples of
v21_resample placed as R2: run C's galaxies (1x orbits and particles, new seeds) and run B's (2x orbits and particles),
both with Sgr at lam = 1.03.

    levels(eps)     time-step levels gyrfalcON assigns R2's bodies at t=-3 (falcON nbody.h assign_level: a body takes
                    the longest level whose step is <= sqrt(2) x its fea step), and the fraction capped at the top
    make_targets()  local: NT test points per group and their smooth-model accelerations for each Sgr size -> OUT_LOCAL
    run_grid()      obshpc job (softening_test.sbatch): getgravity at the test points for every source and eps
                    -> OUT_OBS/grid.npz
    errors()        local: force error vs the smooth model per group, eps and source; optimal eps per group and
                    source; its N scaling over the R2 family, extrapolated to 2x and compared with run B's sample

    import softening as sf
    sf.levels(0.1)
    sf.make_targets()      # then copy targets.npz and sinks.nemo to OUT_OBS and sbatch softening_test.sbatch
    sf.errors()
"""
import json, os, sys
sys.path.insert(0, '/home/ana/projects/glossary/scripts')
sys.path.insert(0, '/home/abonaca/projects/glossary/scripts')
import numpy as np
import agama
import v21_ics as vi

ROOT = vi.ROOT
R2 = 'runs_mw_triax_full/R2'
ICS_LOCAL = os.path.join(ROOT, 'output', 'v21_sim', 'ics')
ICS_OBS = '/carnegie/nobackup/users/abonaca/v21_sim/ics'
OUT_LOCAL = os.path.join(ROOT, 'output', 'tests', 'softening')
OUT_OBS = '/carnegie/nobackup/users/abonaca/v21_sim/tests/softening'
EPS = np.array([0.02, 0.03, 0.05, 0.07, 0.1, 0.14, 0.2, 0.3, 0.5])
# label, N relative to the fiducial, Sgr size, source: ('sub', f) = R2 subsampled to f, else a path under ICS_OBS
SOURCES = [('R2 x1/4', 0.25, 1., ('sub', 0.25)),
           ('R2 x1/2', 0.5, 1., ('sub', 0.5)),
           ('R2 x1', 1., 1., R2 + '.nemo'),
           ('C x1', 1., 1.03, 'x1_s2/v21.nemo'),
           ('B x2', 2., 1.03, 'x2_s3/v21.nemo')]
LAMS = (1., 1.03)
FEA, KMAX, NLEV = 0.2, 8, 3
NT = 20000
NMW_STARS = vi.MW_COUNTS['nbody_stars']      # in R2, MW stars come first in the MW block
NSGR_STARS = vi.SGR_COUNTS['nstar']          # in R2, Sgr stars come first in the Sgr block
GROUPS = ('mw_stars_in', 'mw_stars_out', 'mw_halo', 'lmc', 'sgr_stars', 'sgr_halo')


def _r2(ics=ICS_LOCAL):
    xv, m = agama.readSnapshot(os.path.join(ics, R2 + '.nemo'))
    comps = json.load(open(os.path.join(ics, R2 + '.json')))['components']
    return xv, m, comps


def model_potentials(sgr_lam=1.):
    """Smooth models of the components about their own origins, with Sgr at size sgr_lam (positions x lam at fixed
    mass, as v21_resample / v21_tune.build_ics), and the origins (G=1 units of v21_ics)."""
    pmw = agama.Potential(agama.Potential(os.path.join(ICS_LOCAL, 'mw_triax_full', 'mw_model_triax_halo.ini')),
                          agama.Potential(type='Spheroid', mass=51600, scaleRadius=0.2, outerCutoffRadius=1.8,
                                          gamma=0, beta=1.8),
                          agama.Potential(type='Disk', SurfaceDensity=3803.5, ScaleRadius=3.0, ScaleHeight=-0.4))
    rl = 1.5**0.6 * 8.5                       # make_lmc(mass=1.5e11)
    plmc = agama.Potential(type='spheroid', gamma=1, beta=3, alpha=1, scaleradius=rl, mass=1.5e11 / vi.MASS_UNIT,
                           outercutoffradius=rl * 10)
    s = vi.SGR_SCALE                          # make_sgr, then run_sim.sh's snapscale
    r = s['rscale'] * sgr_lam
    psgr = agama.Potential(agama.Potential(type='king', mass=1000 * s['mscale'], scaleradius=r, w0=4),
                           agama.Potential(type='spheroid', mass=18000 * s['mscale'], scaleradius=8 * r,
                                           gamma=0, beta=3, alpha=1, outercutoffradius=4.5 * r, cutoffstrength=2))
    pots = dict(mw=pmw, lmc=plmc, sgr=psgr)
    origins = dict(mw=np.zeros(3), lmc=vi.initial_phase('lmc')[0], sgr=vi.initial_phase('sgr')[0])
    return pots, origins


def model_acc(x, sgr_lam=1.):
    """Acceleration of the summed smooth models at positions x (N, 3)."""
    pots, org = model_potentials(sgr_lam)
    return sum(p.force(x - org[k]) for k, p in pots.items())


def levels(eps=0.1, fea=FEA, kmax=KMAX, nlev=NLEV):
    """Levels gyrfalcON assigns R2's bodies at t=-3 for softening eps (fea criterion tau = fea sqrt(eps/|a|)).
    Returns the counts per level and the fraction, per component, whose wanted level is above the highest."""
    xv, m, comps = _r2()
    a = np.linalg.norm(model_acc(xv[:, :3]), axis=1)
    want = np.ceil(-np.log2(fea * np.sqrt(eps / a) * np.sqrt(2)))
    lev = np.clip(want, kmax, kmax + nlev - 1)
    counts = [int((lev == l).sum()) for l in range(kmax, kmax + nlev)]
    top = kmax + nlev - 1
    sl = dict(mw_stars=slice(0, NMW_STARS), mw_halo=slice(NMW_STARS, comps['mw'][1]),
              lmc=slice(*comps['lmc']), sgr=slice(*comps['sgr']))
    capped = {k: float(np.mean(want[s] > top)) for k, s in sl.items()}
    print('eps %g: levels 2^-%d..2^-%d = %s; capped %.3f (%s)' % (eps, kmax, top, counts, np.mean(want > top),
          ', '.join('%s %.3f' % kv for kv in capped.items())))
    return dict(counts=counts, capped=capped, want=want)


def _groups(xv, comps):
    """Index arrays of the test groups in R2."""
    pots, org = model_potentials()
    x = xv[:, :3]
    mw_st = np.arange(0, NMW_STARS)
    R = np.hypot(x[mw_st, 0], x[mw_st, 1])
    mw_h = np.arange(NMW_STARS, comps['mw'][1])
    lmc = np.arange(*comps['lmc'])
    sgr_st = np.arange(comps['sgr'][0], comps['sgr'][0] + NSGR_STARS)
    sgr_h = np.arange(comps['sgr'][0] + NSGR_STARS, comps['sgr'][1])
    return dict(mw_stars_in=mw_st[R < 6], mw_stars_out=mw_st[R >= 6],
                mw_halo=mw_h[np.linalg.norm(x[mw_h], axis=1) < 30],
                lmc=lmc[np.linalg.norm(x[lmc] - org['lmc'], axis=1) < 10],
                sgr_stars=sgr_st, sgr_halo=sgr_h)


def _lamkey(lam):
    return 'acc_lam%g' % lam


def make_targets(nt=NT, seed=0, out=OUT_LOCAL):
    """NT random R2 particles per group as test points (sinks.nemo), with the smooth-model accelerations there for
    every Sgr size in LAMS (targets.npz)."""
    rng = np.random.default_rng(seed)
    xv, m, comps = _r2()
    idx, grp = [], []
    for g, ii in _groups(xv, comps).items():
        idx.append(rng.choice(ii, min(nt, len(ii)), replace=False))
        grp += [g] * len(idx[-1])
    idx = np.concatenate(idx)
    acc = {_lamkey(l): model_acc(xv[idx, :3], l) for l in LAMS}
    os.makedirs(out, exist_ok=True)
    np.savez(os.path.join(out, 'targets.npz'), idx=idx, group=np.array(grp), **acc)
    f = os.path.join(out, 'sinks.nemo')
    if os.path.exists(f):
        os.remove(f)
    agama.writeSnapshot(f, (xv[idx], m[idx]), 'nemo')
    print('%d test points in %s' % (len(idx), out))


def _subsample(f, d, seed=1):
    """R2 with each component randomly subsampled to fraction f (masses / f)."""
    xv, m, comps = _r2(ICS_OBS)
    rng = np.random.default_rng(seed)
    keep = np.concatenate([a + np.sort(rng.choice(b - a, int(round(f * (b - a))), replace=False))
                           for a, b in comps.values()])
    out = os.path.join(d, 'src_f%g.nemo' % f)
    if os.path.exists(out):
        os.remove(out)
    agama.writeSnapshot(out, (xv[keep], m[keep] / f), 'nemo')
    return out


def run_grid(sources=SOURCES, eps_grid=EPS, d=OUT_OBS, theta=0.6, kernel=1):
    """getgravity (falcON tree, gyrfalcON's kernel and opening angle) at the test points for every source and eps."""
    sinks = os.path.join(d, 'sinks.nemo')
    nsink = len(np.load(os.path.join(d, 'targets.npz'))['idx'])
    acc = np.zeros((len(sources), len(eps_grid), nsink, 3))
    g, txt = os.path.join(d, 'tmp_grav.nemo'), os.path.join(d, 'tmp_grav.txt')
    for i, (label, nrel, lam, src) in enumerate(sources):
        tmp = isinstance(src, tuple)
        path = _subsample(src[1], d) if tmp else os.path.join(ICS_OBS, src)
        for j, e in enumerate(eps_grid):
            for t in (g, txt):
                if os.path.exists(t):
                    os.remove(t)
            vi._nemo('getgravity srce=%s sink=%s out=%s eps=%g kernel=%d theta=%g' % (path, sinks, g, e, kernel, theta))
            vi._nemo('s2a %s %s write=a header=f' % (g, txt))
            acc[i, j] = np.loadtxt(txt)
            print('%s eps %g done' % (label, e), flush=True)
        if tmp:
            os.remove(path)
    for t in (g, txt):
        os.remove(t)
    np.savez(os.path.join(d, 'grid.npz'), acc=acc, labels=np.array([s[0] for s in sources]),
             nrel=np.array([s[1] for s in sources]), lam=np.array([s[2] for s in sources]),
             eps=np.array(eps_grid), theta=theta, kernel=kernel)


def errors(d=OUT_LOCAL):
    """Relative force error |a_tree - a_model| / |a_model| per group: rms over the group's test points for every
    source and eps, and the eps of least rms error (parabola in log eps through the three grid points about the
    minimum). The slope of log eps_opt vs log N over the R2 family (1/4, 1/2, 1) is extrapolated to 2x and compared
    with the eps_opt measured on run B's sample; run C's sample gives the scatter between two 1x samples."""
    t, gr = np.load(os.path.join(d, 'targets.npz')), np.load(os.path.join(d, 'grid.npz'))
    acc, eps, labels, nrel, lam = gr['acc'], gr['eps'], list(gr['labels']), gr['nrel'], gr['lam']
    a0 = np.stack([t[_lamkey(l)] for l in lam])[:, None]                      # (source, 1, point, 3)
    rel = np.linalg.norm(acc - a0, axis=-1) / np.linalg.norm(a0, axis=-1)
    fam = np.array([l.startswith('R2') for l in labels])
    out = {}
    print('%-12s ' % 'eps_opt [kpc]' + ' '.join('%9s' % l for l in labels) + '   slope  R2 fit at 2x')
    for g in GROUPS:
        s = t['group'] == g
        rms = np.sqrt(np.mean(rel[:, :, s]**2, axis=-1))                    # (source, eps)
        eopt = []
        for i in range(len(labels)):
            k = int(np.clip(np.argmin(rms[i]), 1, len(eps) - 2))
            c = np.polyfit(np.log(eps[k - 1:k + 2]), np.log(rms[i, k - 1:k + 2]), 2)
            eopt.append(np.exp(-c[1] / (2 * c[0])) if c[0] > 0 else eps[np.argmin(rms[i])])
        eopt = np.array(eopt)
        slope, icpt = np.polyfit(np.log(nrel[fam]), np.log(eopt[fam]), 1)
        out[g] = dict(rms=rms, eps_opt=eopt, slope=slope, eps_opt_x2_fit=np.exp(icpt + slope * np.log(2.)))
        print('%-12s ' % g + ' '.join('%9.3f' % e for e in eopt) + '   %5.2f  %.3f' % (slope, out[g]['eps_opt_x2_fit']))
    return out


def plot_errors(res=None, d=OUT_LOCAL, fname='softening_force_error.png'):
    """rms relative force error vs eps, one panel per group, one line per source."""
    import matplotlib.pyplot as plt
    res = res or errors(d)
    gr = np.load(os.path.join(d, 'grid.npz'))
    fig, axs = plt.subplots(2, 3, figsize=(12, 7), sharex=True)
    for ax, g in zip(axs.flat, GROUPS):
        for i, l in enumerate(gr['labels']):
            ax.loglog(gr['eps'], res[g]['rms'][i], 'o-', label=l)
        ax.axvline(0.1, color='0.6', ls=':')
        ax.text(0.05, 0.92, g.replace('_', ' '), transform=ax.transAxes)
        ax.set_xlabel('softening [kpc]')
    for ax in axs[:, 0]:
        ax.set_ylabel('rms relative force error')
    axs[0, 0].legend(loc='lower left')
    plt.tight_layout()
    plt.savefig(os.path.join(ROOT, 'plots', fname), dpi=200)


# particles in each group's whole component at the fiducial (x1) resolution
N_X1 = dict(mw_stars_in=1e6, mw_stars_out=1e6, mw_halo=4e6, lmc=1e6, sgr_stars=2e5, sgr_halo=2e5)


def plot_eps_opt(res=None, d=OUT_LOCAL, fname='softening_eps_opt_vs_n.png'):
    """Softening of least rms force error vs the number of particles in the group's component: R2 subsamples
    (filled circles, with the power-law fit), C (open square, x1 resampled) and B (star, x2)."""
    import matplotlib.pyplot as plt
    res = res or errors(d)
    gr = np.load(os.path.join(d, 'grid.npz'))
    labels, nrel = list(gr['labels']), gr['nrel']
    fam = np.array([l.startswith('R2') for l in labels])
    iC, iB = labels.index('C x1'), labels.index('B x2')
    fig, ax = plt.subplots(figsize=(9, 5))
    for k, g in enumerate(GROUPS):
        c = 'C%d' % k
        n, e = N_X1[g] * nrel, res[g]['eps_opt']
        ax.loglog(n[fam], e[fam], 'o', color=c, label='%s (%+.2f)' % (g.replace('_', ' '), res[g]['slope']))
        nn = np.geomspace(n[fam].min(), n[iB], 10)
        ax.loglog(nn, res[g]['eps_opt_x2_fit'] * (nn / (2 * N_X1[g]))**res[g]['slope'], '-', color=c, lw=1)
        ax.loglog(n[iC], e[iC], 's', mfc='none', color=c)
        ax.loglog(n[iB], e[iB], '*', ms=12, color=c)
    ax.axhline(0.1, color='0.6', ls=':')
    ax.plot([], [], 'ko', label='R2 x1/4, x1/2, x1 (line: fit)')
    ax.plot([], [], 'ks', mfc='none', label='C x1')
    ax.plot([], [], 'k*', ms=12, label='B x2')
    ax.set_xlabel('number of particles in the component')
    ax.set_ylabel('softening of least force error [kpc]')
    ax.legend(fontsize='small', loc='center left', bbox_to_anchor=(1.02, 0.5))
    plt.tight_layout()
    plt.savefig(os.path.join(ROOT, 'plots', fname), dpi=200)
