"""
Ground truth from run A (round 20 run 7 with a snapshot every 2^-8 time units = 3.82 Myr, 769 snapshots,
v21_sim/adopted/r20run07) for testing time-evolving potential models of the MW + LMC + Sgr:

  1. centres()  MW, LMC and Sgr centres (positions, velocities) at all 769 snapshots, tracked as in the tuning runs
                (v21_tune.track_centres); with the trajectories of a fixed set of tracer particles (select_tracers)
                read in the same pass -> OUT/centres_dense.npz, OUT/tracers.npz
  2. forces(k)  falcON tree accelerations and potentials (gyrfalcON's eps, kernel, theta) at fixed test points
                (test_points, placed relative to the MW, LMC and Sgr centres of each snapshot) from all particles
                and from each half (even / odd particle index, masses doubled) -> OUT/forces/snapNNN.npz. The two
                halves estimate the particle noise of the full-sample force: var(full) ~ var(even - odd) / 4.
  3. The tracers' trajectories are orbits in the true (live) potential: integrating their t=-3 states in a model
     potential and comparing with them tests the model where it is used.

Frame: the simulation's (inertial) frame throughout; MW-centred quantities are differences from centres['mw'].
Units: kpc, km/s, mass 232500 Msun, G = 1, time unit 0.9778 Gyr.

    import evpot_truth as et
    et.centres()                # obshpc job, obs/evpot_truth.sbatch centres
    et.forces(k) for k in SNAPS # obshpc array job, obs/evpot_truth.sbatch forces

Run: environment variable EVPOT_RUN (RUNS; default 'A'). 'B' is run B (2x particles, centre-of-mass placement,
snapshots every 1/8 = 122 Myr only, so no dense centres or tracers: its centres.npz is used as centres_dense.npz).
Its snapshots 8, 16, 20, 24 are at the times of A's 256, 512, 640, 768.
"""
import json
import os
import numpy as np
import agama
import nemo_stream as ns
import v21_ics as vi
import v21_tune as vt

V = '/carnegie/nobackup/users/abonaca/v21_sim'
# run -> (directory under adopted/, number of snapshots, snapshots of the slice maps: t = -3, -2, -1, -0.5, 0)
RUNS = dict(A=('r20run07', 769, (0, 256, 512, 640, 768)),
            B=('r20run07_x2_s3_com', 25, (0, 8, 16, 20, 24)))
RUNID = os.environ.get('EVPOT_RUN', 'A')
_name, NSNAP, SLICE_SNAPS = RUNS[RUNID]
RUN = os.path.join(V, 'adopted', _name)
EVOL = os.path.join(RUN, 'evol.nemo')
OUT = os.path.join(V, 'evpot', _name)
LOCAL = '/home/ana/projects/glossary/output/v21_sim/evpot/' + _name
PLOT_PREFIX = 'evpot' if RUNID == 'A' else 'evpot_' + RUNID       # plot file names: run A's unchanged
# getgravity: run A's softening and kernel; opening angle 0.2, not gyrfalcON's default 0.6, because the reference
# should be the particles' own potential: tree vs direct-sum acceleration errors measured on a 2e5-particle Plummer
# model at 300 points: rms 2.2% (max 16%) at theta 0.6, 0.88% at 0.4, 0.26% (max 1.5%) at 0.2. Run A itself ran with
# theta 0.6, so its particles (and the tracers) felt forces with that extra noise.
EPS, KERNEL, THETA = 0.1, 1, 0.2
SNAPS = np.arange(NSNAP)                          # force snapshots: all of the run's (A: every 2^-8 = 3.82 Myr)
SEED = 20261222

# tracer groups: (name, component, number, selection at t=0 relative to the MW centre or the body)
TRACERS = (('mw_halo_5_10', 'mw_halo', 1500, (5, 10)), ('mw_halo_10_20', 'mw_halo', 1500, (10, 20)),
           ('mw_halo_20_40', 'mw_halo', 1500, (20, 40)), ('mw_halo_40_80', 'mw_halo', 1500, (40, 80)),
           ('mw_halo_80_160', 'mw_halo', 1500, (80, 160)), ('mw_disc', 'mw_stars', 3000, (4, 12)),
           ('sgr_stars', 'sgr_stars', 10000, None), ('sgr_halo', 'sgr_halo', 2000, None),
           ('lmc', 'lmc', 3000, None))
# test points: (group, centre, number, log-uniform radius range [kpc]); 'disc': uniform in R, |z| < 2 kpc
POINTS = (('mw', 'mw', 30000, (1., 300.)), ('disc', 'mw', 5000, (2., 20.)),
          ('lmc', 'lmc', 5000, (0.5, 50.)), ('sgr', 'sgr', 5000, (0.2, 20.)))


def comps():
    """Component ranges of the run (R2's particle order), star counts from the run's ics.json if it has one (resampled
    runs), else run A's."""
    f = os.path.join(RUN, 'ics.json')
    if os.path.exists(f):
        info = json.load(open(f))
        c, nst, nsg = info['components'], info['nmw_stars'], info['nsgr_stars']
    else:
        c = json.load(open(vt.BASE_ICS + '.json'))['components']
        nst, nsg = vi.MW_COUNTS['nbody_stars'], vt.NSGR_STARS
    return dict(mw_stars=(c['mw'][0], c['mw'][0] + nst), mw_halo=(c['mw'][0] + nst, c['mw'][1]),
                lmc=tuple(c['lmc']), sgr_stars=(c['sgr'][0], c['sgr'][0] + nsg), sgr_halo=(c['sgr'][0] + nsg,
                c['sgr'][1])), c


def select_tracers():
    """Indices of the tracer particles, chosen at t=0 with the 1/8-grid centres of run A (centres.npz): MW halo
    particles in shells of Galactocentric radius, disc stars at R = 4-12 kpc, and random Sgr stars, Sgr dark matter
    and LMC particles. -> OUT/tracer_index.npz"""
    rng = np.random.default_rng(SEED)
    ranges, _ = comps()
    idx = ns.index(EVOL)
    _, xv, _ = ns.snapshot(EVOL, len(idx) - 1, idx)
    mw0 = np.load(os.path.join(RUN, 'centres.npz'))['mw'][-1, :3]
    out, groups = [], []
    for name, comp, n, sel in TRACERS:
        a, b = ranges[comp]
        cand = np.arange(a, b)
        if sel is not None:
            x = xv[a:b, :3] - mw0
            r = np.hypot(x[:, 0], x[:, 1]) if comp == 'mw_stars' else np.linalg.norm(x, axis=1)
            ok = (r >= sel[0]) & (r < sel[1])
            if comp == 'mw_stars':
                ok &= np.abs(x[:, 2]) < 1.
            cand = cand[ok]
        pick = np.sort(rng.choice(cand, size=min(n, len(cand)), replace=False))
        out.append(pick)
        groups += [name] * len(pick)
        print('%-16s %6d of %8d candidates' % (name, len(pick), len(cand)), flush=True)
    os.makedirs(OUT, exist_ok=True)
    np.savez(os.path.join(OUT, 'tracer_index.npz'), index=np.concatenate(out), group=np.array(groups))


def centres():
    """Centres at all snapshots and the tracers' trajectories, in one pass over evol.nemo. Runs with only the 1/8
    snapshots (not A): their centres.npz already covers every snapshot; copied, no tracers."""
    if RUNID != 'A':
        os.makedirs(OUT, exist_ok=True)
        g = dict(np.load(os.path.join(RUN, 'centres.npz')))
        if len(g['times']) != NSNAP:
            raise RuntimeError('%s: centres.npz has %d snapshots, run %d' % (RUN, len(g['times']), NSNAP))
        np.savez(os.path.join(OUT, 'centres_dense.npz'), **g)
        return
    f = os.path.join(OUT, 'tracer_index.npz')
    if not os.path.exists(f):
        select_tracers()
    tix = np.load(f)['index']
    idx = ns.index(EVOL)
    traj = np.zeros((len(tix), len(idx), 6), np.float32)
    _, c = comps()

    def snaps():
        for k in range(len(idx)):
            t, xv, m = ns.snapshot(EVOL, k, idx)
            traj[:, k] = xv[tix]
            if k % 50 == 0:
                print('snapshot %d / %d, t = %.4f' % (k, len(idx), t), flush=True)
            yield t, xv, m
    tr = vt.track_centres(EVOL, c, vt.run_theta(20, 7), snapshots=snaps())
    np.savez(os.path.join(OUT, 'centres_dense.npz'), **tr)
    np.savez(os.path.join(OUT, 'tracers.npz'), index=tix, group=np.load(f)['group'], times=tr['times'], traj=traj)
    # the 1/8 grid must reproduce the tuning-style tracking of A (centres.npz)
    g = np.load(os.path.join(RUN, 'centres.npz'))
    dmax = max(np.abs(tr[b][::32] - g[b]).max() for b in ('mw', 'lmc', 'sgr'))
    print('dense tracking on the 1/8 grid minus centres.npz: max |diff| = %.3g' % dmax, flush=True)


def test_points():
    """Test points relative to their centre (MW, LMC or Sgr): dict group -> (centre name, (n, 3) offsets)."""
    rng = np.random.default_rng(SEED + 1)
    out = {}
    for g, cen, n, (r0, r1) in POINTS:
        if g == 'disc':
            R, phi = rng.uniform(r0, r1, n), rng.uniform(0, 2 * np.pi, n)
            x = np.column_stack((R * np.cos(phi), R * np.sin(phi), rng.uniform(-2, 2, n)))
        else:
            r = np.exp(rng.uniform(np.log(r0), np.log(r1), n))
            u = rng.normal(size=(n, 3))
            x = r[:, None] * u / np.linalg.norm(u, axis=1)[:, None]
        out[g] = (cen, x)
    return out


def _gravity(src, sink, d):
    """falcON tree potential and acceleration at the sink positions -> (n, 4): pot, ax, ay, az."""
    g, txt = os.path.join(d, 'grav.nemo'), os.path.join(d, 'grav.txt')
    for t in (g, txt):
        if os.path.exists(t):
            os.remove(t)
    vi._nemo('getgravity srce=%s sink=%s out=%s eps=%g kernel=%d theta=%g' % (src, sink, g, EPS, KERNEL, THETA))
    vi._nemo('s2a %s %s write=p,a header=f' % (g, txt))
    out = np.loadtxt(txt)
    for t in (g, txt):
        os.remove(t)
    return out


def forces(k):
    """Potential and acceleration at the test points of snapshot k from all particles and from the even- and
    odd-index halves -> OUT/forces/snapKKK.npz (positions in the simulation frame)."""
    cen = np.load(os.path.join(OUT, 'centres_dense.npz'))
    idx = ns.index(EVOL)
    t, xv, m = ns.snapshot(EVOL, k, idx)
    if abs(t - cen['times'][k]) > 1e-6:
        raise RuntimeError('snapshot %d time %g vs centres %g' % (k, t, cen['times'][k]))
    d = os.path.join(OUT, 'forces', 'tmp%03d' % k)
    os.makedirs(d, exist_ok=True)               # also creates OUT/forces
    tp = test_points()
    groups, pos = [], []
    for g, (c, x) in tp.items():
        pos.append(x + cen[c][k, :3])
        groups += [g] * len(x)
    pos = np.vstack(pos)
    sink = os.path.join(d, 'sink.nemo')
    agama.writeSnapshot(sink, (np.hstack((pos, np.zeros_like(pos))), np.zeros(len(pos))), 'nemo')
    res = {}
    for lab, sel, fac in (('all', slice(None), 1.), ('even', slice(0, None, 2), 2.), ('odd', slice(1, None, 2), 2.)):
        src = os.path.join(d, 'src.nemo')
        agama.writeSnapshot(src, (xv[sel], m[sel] * fac), 'nemo')
        res[lab] = _gravity(src, sink, d)
        os.remove(src)
    os.remove(sink)
    os.rmdir(d)
    np.savez(os.path.join(OUT, 'forces', 'snap%03d.npz' % k), time=t, pos=pos, group=np.array(groups),
             **{'pot_' + l: r[:, 0] for l, r in res.items()}, **{'acc_' + l: r[:, 1:4] for l, r in res.items()})
    print('snapshot %d (t = %.4f): %d points' % (k, t, len(pos)), flush=True)


# slice grids for maps: planes through the MW centre, (name, extent [kpc], pixels per side)
SLICES = (('xy', 25., 201), ('xz', 25., 201), ('yz', 25., 201), ('xy', 150., 201), ('xz', 150., 201), ('yz', 150., 201))


def slice_points():
    """Grid points of SLICES relative to the MW centre: list of (plane, extent, n, (n*n, 3) offsets)."""
    out = []
    for plane, L, n in SLICES:
        u = np.linspace(-L, L, n)
        a, b = np.meshgrid(u, u, indexing='xy')
        x = np.zeros((n * n, 3))
        i, j = {'xy': (0, 1), 'xz': (0, 2), 'yz': (1, 2)}[plane]
        x[:, i], x[:, j] = a.ravel(), b.ravel()
        out.append((plane, L, n, x))
    return out


def slice_forces(k):
    """Reference potential and acceleration (all, even, odd) on the slice grids of snapshot k -> OUT/slices/snapKKK.npz."""
    cen = np.load(os.path.join(OUT, 'centres_dense.npz'))
    idx = ns.index(EVOL)
    t, xv, m = ns.snapshot(EVOL, k, idx)
    d = os.path.join(OUT, 'slices', 'tmp%03d' % k)
    os.makedirs(d, exist_ok=True)
    pos = np.vstack([x for *_, x in slice_points()]) + cen['mw'][k, :3]
    sink = os.path.join(d, 'sink.nemo')
    agama.writeSnapshot(sink, (np.hstack((pos, np.zeros_like(pos))), np.zeros(len(pos))), 'nemo')
    res = {}
    for lab, sel, fac in (('all', slice(None), 1.), ('even', slice(0, None, 2), 2.), ('odd', slice(1, None, 2), 2.)):
        src = os.path.join(d, 'src.nemo')
        agama.writeSnapshot(src, (xv[sel], m[sel] * fac), 'nemo')
        res[lab] = _gravity(src, sink, d)
        os.remove(src)
    os.remove(sink)
    os.rmdir(d)
    np.savez(os.path.join(OUT, 'slices', 'snap%03d.npz' % k), time=t, pos=pos,
             **{'pot_' + l: r[:, 0] for l, r in res.items()}, **{'acc_' + l: r[:, 1:4] for l, r in res.items()})
    print('slices of snapshot %d (t = %.4f): %d points' % (k, t, len(pos)), flush=True)
