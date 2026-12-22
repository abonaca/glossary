"""
Resolution and sampling tests of the fiducial run (round 20 run 7), all evolved from t=-3 to 0 with eps=0.1 kmax=8
fea=0.2 (v21_sim/adopted/):
    run7  tune/round20/run07        the tuning run (Nlev=3, snapshots every 1/8)
    A     adopted/r20run07          byte-identical ICs, a snapshot every 2^-8 (obs/adopted_run.sbatch 20 7)
    B     adopted/r20run07_x2_s3    2x orbits and particles, new seeds, same theta (obs/resample_run.sbatch x2_s3 20 7)
    C     adopted/r20run07_x1_s2    1x, new seeds, same theta (obs/resample_run.sbatch x1_s2 20 7)
    D     adopted/r20run07_nlev4    byte-identical ICs, Nlev=4 (obs/adopted_run.sbatch 20 7 0.125 4)
Centres are tracked as in the tuning runs (v21_tune.track_centres on the 1/8 grid; A's grid is cut out of its dense
output), with B's and C's particle ranges and star counts from their ics.json.

    centres('B')    # on obshpc -> <run dir>/centres.npz (obs/fiducial_centres.sbatch)
    fetch()         # locally: rsync the centres.npz files to output/v21_sim/
    compare()       # locally: t=0 misses, differences from run 7 and observable offsets
"""
import sys, os, json, subprocess
sys.path.insert(0, '/home/ana/projects/glossary/scripts')
sys.path.insert(0, '/home/abonaca/projects/glossary/scripts')
sys.path.insert(0, '/home/ana/projects/glossary/scripts/tune_analysis')
sys.path.insert(0, '/home/abonaca/projects/glossary/scripts/tune_analysis')
import numpy as np

V = '/carnegie/nobackup/users/abonaca/v21_sim'
LOCAL = '/home/ana/projects/glossary/output/v21_sim'
RUNS = dict(run7='tune/round20/run07', A='adopted/r20run07', B='adopted/r20run07_x2_s3',
            C='adopted/r20run07_x1_s2', D='adopted/r20run07_nlev4')
LABELS = dict(run7='run 7', A='A (dense)', B='B (2x N)', C='C (new seeds)', D='D (Nlev 4)')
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


def fetch(names=tuple(RUNS)):
    """Copy the runs' centres.npz from obshpc to LOCAL/<run dir>/."""
    for n in names:
        os.makedirs(os.path.join(LOCAL, RUNS[n]), exist_ok=True)
        subprocess.run(['rsync', '-a', 'obs:%s/%s/centres.npz' % (V, RUNS[n]), os.path.join(LOCAL, RUNS[n]) + '/'],
                       check=True)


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
    print('\nobservable offsets (run - target) in units of the observational uncertainty:')
    print('               %s' % '  '.join('%8s' % c for c in oc.COLS[2:]))
    for body in ('lmc', 'sgr'):
        for n in names:
            o = oc.miss_offsets(miss[n])[body]
            print('%s %-14s %s' % (body, LABELS[n], '  '.join('%+8.2f' % x for x in o[2:] / np.array(oc.SIGMA[body][2:]))))
    return tr, miss
