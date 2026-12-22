"""
Resolution and sampling tests of the fiducial run (round 20 run 7), all evolved from t=-3 to 0 with eps=0.1 kmax=8
fea=0.2 (v21_sim/adopted/):
    run7  tune/round20/run07        the tuning run (Nlev=3, snapshots every 1/8)
    A     adopted/r20run07          byte-identical ICs, a snapshot every 2^-8 (obs/adopted_run.sbatch 20 7)
    D     adopted/r20run07_nlev4    byte-identical ICs, Nlev=4 (obs/adopted_run.sbatch 20 7 0.125 4)
    B0    adopted/r20run07_x2_s3    2x orbits and particles, new seeds, LMC and Sgr model origins at theta
                                    (obs/resample_run.sbatch x2_s3 20 7 0.125 origin)
    C0    adopted/r20run07_x1_s2    1x, new seeds, model origins at theta (... x1_s2 20 7 0.125 origin)
    B     adopted/r20run07_x2_s3_com  as B0, every galaxy's centre of mass at run 7's (obs/resample_run.sbatch x2_s3 20 7)
    C     adopted/r20run07_x1_s2_com  as C0, centres of mass at run 7's
    s4, s5, s6  adopted/r20run07_x1_s{4,5,6}_com  1x, seeds (4,4,45), (5,5,46), (6,6,47), centres of mass at run 7's
The five 1x realisations of the fiducial with run 7's bulk state are REALISATIONS = run7, C, s4, s5, s6.
Centres are tracked as in the tuning runs (v21_tune.track_centres on the 1/8 grid; A's grid is cut out of its dense
output), with the resampled runs' particle ranges and star counts from their ics.json.

    centres('B')        # on obshpc -> <run dir>/centres.npz (obs/fiducial_centres.sbatch B C ...)
    ics_com(names)      # on obshpc -> <run dir>/ics_com.npz: centres of mass of MW, LMC, Sgr in ics.nemo
    fetch()             # locally: rsync the centres.npz (and ics_com.npz) files to output/v21_sim/
    compare(names)      # locally: t=0 misses, differences from run 7, separation over time, observable offsets
    timing(names)       # locally: time and miss of each run's closest approach to the target (orbit integration)
    com_check(names)    # locally: initial centre-of-mass offsets from run 7 and J20's forecast of their effect
    dispersion()        # locally: spread of the t=0 misses over the 1x realisations
"""
import sys, os, json, subprocess
sys.path.insert(0, '/home/ana/projects/glossary/scripts')
sys.path.insert(0, '/home/abonaca/projects/glossary/scripts')
sys.path.insert(0, '/home/ana/projects/glossary/scripts/tune_analysis')
sys.path.insert(0, '/home/abonaca/projects/glossary/scripts/tune_analysis')
import numpy as np

V = '/carnegie/nobackup/users/abonaca/v21_sim'
LOCAL = '/home/ana/projects/glossary/output/v21_sim'
RUNS = dict(run7='tune/round20/run07', A='adopted/r20run07', D='adopted/r20run07_nlev4',
            B0='adopted/r20run07_x2_s3', C0='adopted/r20run07_x1_s2',
            B='adopted/r20run07_x2_s3_com', C='adopted/r20run07_x1_s2_com',
            s4='adopted/r20run07_x1_s4_com', s5='adopted/r20run07_x1_s5_com', s6='adopted/r20run07_x1_s6_com')
LABELS = dict(run7='run 7', A='A (dense)', D='D (Nlev 4)', B0='B0 (2x, origin)', C0='C0 (1x s2, origin)',
              B='B (2x, com)', C='C (1x s2, com)', s4='1x s4 (com)', s5='1x s5 (com)', s6='1x s6 (com)')
REALISATIONS = ('run7', 'C', 's4', 's5', 's6')
K, I = 20, 7


def centres(name):
    """LMC, Sgr and MW centres of run name on the 1/8 grid -> <run dir>/centres.npz (on obshpc)."""
    import v21_tune as vt
    d = os.path.join(V, RUNS[name])
    f, tmp = os.path.join(d, 'evol.nemo'), False
    if name == 'A':
        import mw_prograde
        f, tmp = mw_prograde.grid_file(d), True
    if os.path.exists(os.path.join(d, 'ics.json')):
        info = json.load(open(os.path.join(d, 'ics.json')))
        comps, theta = info['components'], np.array(info['theta'])
        counts = dict(nmw_stars=info['nmw_stars'], nsgr_stars=info['nsgr_stars'])
    else:
        comps, theta, counts = json.load(open(vt.BASE_ICS + '.json'))['components'], vt.run_theta(K, I), {}
    tr = vt.track_centres(f, comps, theta, **counts)
    np.savez(os.path.join(d, 'centres.npz'), **tr)
    if tmp:
        os.remove(f)
    print(name, os.path.join(d, 'centres.npz'), counts, flush=True)


def ics_com(names=('run7', 'B0', 'C0')):
    """Mass-weighted centres of mass (MW, LMC, Sgr) of each run's ics.nemo -> <run dir>/ics_com.npz (on obshpc)."""
    import v21_tune as vt, v21_resample as vr
    for n in names:
        d = os.path.join(V, RUNS[n])
        jf = os.path.join(d, 'ics.json')
        comps = json.load(open(jf if os.path.exists(jf) else vt.BASE_ICS + '.json'))['components']
        np.savez(os.path.join(d, 'ics_com.npz'), **vr.com_state(os.path.join(d, 'ics.nemo'), comps))
        print(n, os.path.join(d, 'ics_com.npz'), flush=True)


def fetch(names=tuple(RUNS)):
    """Copy the runs' centres.npz (and ics_com.npz where present) from obshpc to LOCAL/<run dir>/."""
    for n in names:
        os.makedirs(os.path.join(LOCAL, RUNS[n]), exist_ok=True)
        subprocess.run(['rsync', '-a', '--include=centres.npz', '--include=ics_com.npz', '--exclude=*',
                        'obs:%s/%s/' % (V, RUNS[n]), os.path.join(LOCAL, RUNS[n]) + '/'], check=True)


def load(names=tuple(RUNS)):
    return {n: dict(np.load(os.path.join(LOCAL, RUNS[n], 'centres.npz'))) for n in names}


def compare(names=tuple(RUNS)):
    """t=0 misses (endpoint - TARGET) of every run, their differences from run 7, the separation from run 7 over
    time, and the observable offsets against the observational uncertainties."""
    import v21_tune as vt
    import obs_compare as oc
    tr = load(names)
    miss = {n: vt.endpoint(tr[n]) - vt.TARGET for n in names}
    f3, fv = lambda a: ' '.join('%+6.3f' % x for x in a), lambda a: ' '.join('%+6.2f' % x for x in a)
    print('t=0 miss (run - target)      LMC x y z [kpc]       vx vy vz [km/s]   |  Sgr x y z [kpc]        vx vy vz [km/s]')
    for n in names:
        m = miss[n]
        print('%-14s %s  %s  |  %s  %s' % (LABELS[n], f3(m[:3]), fv(m[3:6]), f3(m[6:9]), fv(m[9:])))
    print('tolerance        LMC 0.2 kpc, 1 km/s; Sgr 0.1 kpc, 1 km/s')
    print('\ndifference from run 7         LMC |dr| [kpc] |dv| [km/s]   Sgr |dr| [kpc] |dv| [km/s]')
    for n in names:
        dm = miss[n] - miss['run7']
        print('%-14s %8.3f %8.2f        %8.3f %8.2f' % (LABELS[n], np.linalg.norm(dm[:3]), np.linalg.norm(dm[3:6]),
                                                     np.linalg.norm(dm[6:9]), np.linalg.norm(dm[9:])))
    t = tr['run7']['times'] * 0.9778
    print('\nseparation from run 7 over time, |dr| [kpc] / |dv| [km/s], at t [Gyr] =', ' '.join('%.2f' % x for x in t[::4]))
    for c in ('lmc', 'sgr'):
        for n in names:
            if n == 'run7':
                continue
            rel, rel7 = tr[n][c] - tr[n]['mw'], tr['run7'][c] - tr['run7']['mw']
            dr = np.linalg.norm(rel[:, :3] - rel7[:, :3], axis=1)
            dv = np.linalg.norm(rel[:, 3:] - rel7[:, 3:], axis=1)
            print('  %s %-14s' % (c, LABELS[n]), ' '.join('%.3f/%.2f' % (a, b) for a, b in zip(dr[::4], dv[::4])))
    print('\nobservable offsets (run - target):')
    print('                   %s' % '  '.join('%8s' % c for c in oc.COLS))
    print('                   %s' % '  '.join('%8s' % u for u in oc.UNITS))
    for body in ('lmc', 'sgr'):
        for n in names:
            o = oc.miss_offsets(miss[n])[body]
            print('%s %-14s %s' % (body, LABELS[n], '  '.join('%+8.3f' % x for x in o)))
    return tr, miss


def _rel(tr, c, k=-1):
    """Phase-space coordinates of body c relative to the MW centre at snapshot k."""
    return (tr[c] - tr['mw'])[k]


def timing(names=tuple(RUNS), window=30.):
    """Each run's t=0 LMC and Sgr state integrated +-window Myr in the MW model potential (tune_analysis/softening
    .model_potentials, static): time of closest approach to the target position and the miss there. A few Myr of
    MW-only orbit is accurate enough to tell a timing offset from a miss across the orbit."""
    import agama, softening, v21_tune as vt
    pmw, U = softening.model_potentials()[0]['mw'], 977.8                    # Myr per time unit
    tr, out = load(names), {}
    f = lambda a: ' '.join('%+6.2f' % v for v in a)
    print('%-20s %-4s %9s %9s   %-23s %-23s' % ('run', 'body', 'dt [Myr]', '|dr| kpc', 'dr there [kpc]',
                                               'dv there [km/s]'))
    for n in names:
        for j, c in enumerate(('lmc', 'sgr')):
            s, tg = _rel(tr[n], c), vt.TARGET[6 * j:6 * j + 6]
            tf, xf = agama.orbit(potential=pmw, ic=s, time=window / U, trajsize=6001)
            tb, xb = agama.orbit(potential=pmw, ic=s, time=-window / U, trajsize=6001)
            t, x = np.concatenate((tb[::-1], tf[1:])) * U, np.vstack((xb[::-1], xf[1:]))
            d = np.linalg.norm(x[:, :3] - tg[:3], axis=1)
            k = np.argmin(d)
            out[n, c] = dict(dt=t[k], miss=x[k] - tg)
            print('%-20s %-4s %+9.2f %9.3f   %s   %s' % (LABELS[n], c, t[k], d[k], f(x[k, :3] - tg[:3]),
                                                     f(x[k, 3:] - tg[3:])))
    return out


def com_check(names=('B0', 'C0')):
    """Initial centre-of-mass offsets (LMC and Sgr relative to the MW, kpc and km/s) of each run from run 7's, and
    the t=0 change J20 (round 20's nudge runs, r21_lm) forecasts from them, next to the actual change."""
    import r21_lm, v21_tune as vt
    J = r21_lm.lm_steps(r21_lm._r20())[1]
    com = {n: np.load(os.path.join(LOCAL, RUNS[n], 'ics_com.npz')) for n in ('run7',) + tuple(names)}
    st = lambda n: np.concatenate((com[n]['lmc'] - com[n]['mw'], com[n]['sgr'] - com[n]['mw']))
    tr = load(('run7',) + tuple(names))
    miss = {n: vt.endpoint(tr[n]) - vt.TARGET for n in tr}
    nrm = lambda v: 'LMC %.2f kpc %.2f km/s, Sgr %.2f kpc %.2f km/s' % tuple(np.linalg.norm(v[a:a + 3])
                                                                            for a in (0, 3, 6, 9))
    for n in names:
        d = st(n) - st('run7')
        print('%s: initial COM offset from run 7  %s' % (LABELS[n], np.array2string(d, precision=3, suppress_small=True)))
        print('    J20 forecast t=0 change: %s' % nrm(J @ d))
        print('    actual t=0 change:       %s' % nrm(miss[n] - miss['run7']))


def dispersion(names=REALISATIONS):
    """Mean and standard deviation over realisations of the t=0 misses (kpc, km/s) and of the timing offsets."""
    import v21_tune as vt
    tr = load(names)
    m = np.array([vt.endpoint(tr[n]) - vt.TARGET for n in names])
    tm = timing(names)
    lab = ['LMC x', 'LMC y', 'LMC z', 'LMC vx', 'LMC vy', 'LMC vz', 'Sgr x', 'Sgr y', 'Sgr z', 'Sgr vx', 'Sgr vy',
           'Sgr vz']
    print('\nt=0 misses over %d realisations (%s): mean, std' % (len(names), ', '.join(names)))
    for i, l in enumerate(lab):
        print('  %-7s %+7.3f %7.3f   (tolerance %g)' % (l, m[:, i].mean(), m[:, i].std(ddof=1), vt.TOL[i]))
    for c in ('lmc', 'sgr'):
        dt = np.array([tm[n, c]['dt'] for n in names])
        print('  %s timing offset [Myr]: %s  -> mean %+.2f, std %.2f' % (c, ' '.join('%+.2f' % x for x in dt),
                                                                       dt.mean(), dt.std(ddof=1)))
    return m, tm
