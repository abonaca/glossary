"""
New realisations of the MW, LMC and Sgr models for the fiducial's resolution and sampling tests (run B: 2x orbits
and particles; run C: 1x with new seeds), built directly in the form the runs use, so nothing is flipped or rescaled
afterwards:
  - MW stars' velocities reversed (prograde disc, as tune_analysis/mw_prograde.build did to round 9 run 2),
  - Sgr at the adopted size: run_sim.sh's snapscale with rscale x lam and vscale / sqrt(lam) (lam = SGR_RSCALE),
    i.e. v21_tune.build_ics's rescaling done about the model's origin instead of the sample's centre of mass.

A sample is stored per component in its model frame (origin at the model centre, at rest), with a JSON of counts,
seeds and options:  ICS/<tag>/mw.nemo, lmc.nemo, sgr.nemo, sample.json
place(tag, theta, name) stacks MW (at rest at the origin), LMC and Sgr (shifted by theta's 12 centre values) into
ICS/<tag>/<name>.nemo at t=-3, with <name>.json giving the component ranges (as R2.json) and the star counts.

    import v21_resample as vr
    vr.build_sample('x2_s3', scale=2, seeds=(3, 3, 44))      # run B galaxies (obshpc job, resample_build.sbatch)
    vr.build_sample('x1_s2', scale=1, seeds=(2, 2, 43))      # run C galaxies
    vr.place('x2_s3', vt.theta_v21(), 'v21')                # placed as R2, for the softening test
"""
import json
import os
import time
import numpy as np
import agama
import v21_ics as vi

ICS = '/carnegie/nobackup/users/abonaca/v21_sim/ics'
T_START = vi.T_START
SGR_RSCALE = 1.03                       # v21_tune.SGR_RSCALE (rounds 18 on)


def _write(f, xv, m):
    if os.path.exists(f):
        os.remove(f)
    agama.writeSnapshot(f, (xv, m), 'nemo')


def build_sample(tag, scale=1, seeds=(1, 1, 42), sgr_lam=SGR_RSCALE, prograde=True, ics=ICS):
    """
    MW (make_mw with all orbit and particle numbers x scale), LMC (x scale particles) and Sgr (x scale stars and
    halo particles before refinement), each with its own seed (mw, lmc, sgr), in model frames under ics/tag.
    """
    d = os.path.join(ics, tag)
    os.makedirs(d, exist_ok=True)
    if os.path.exists(os.path.join(d, 'sample.json')):
        raise RuntimeError('%s already holds a sample; move it away first' % d)
    t0 = time.time()
    # MW orbit libraries and weights are kept in d as soon as computed (make_mw checkpoint), so after a failure a
    # rerun reuses them (same model) instead of recomputing ~40 min (2x)
    mw = vi.make_mw(scale=scale, seed=seeds[0], tag='mw_triax_%s' % tag, write=False, checkpoint=d)
    stars, halo = mw['stars'], mw['halo']
    if prograde:
        stars[0][:, 3:6] *= -1
    _write(os.path.join(d, 'mw.nemo'), np.vstack((stars[0], halo[0])), np.hstack((stars[1], halo[1])))
    lmc = vi.make_lmc(nbody=int(round(vi.LMC_NBODY * scale)), seed=seeds[1], write=False)
    _write(os.path.join(d, 'lmc.nemo'), *lmc['snap'])
    sgr = vi.make_sgr(scale=scale, seed=seeds[2], write=False, shift=False)
    xv, m = sgr['snap']
    s = vi.SGR_SCALE
    xv[:, 0:3] *= s['rscale'] * sgr_lam
    xv[:, 3:6] *= s['vscale'] / np.sqrt(sgr_lam)
    m = m * s['mscale']
    _write(os.path.join(d, 'sgr.nemo'), xv, m)
    info = dict(tag=tag, scale=scale, seeds=dict(mw=seeds[0], lmc=seeds[1], sgr=seeds[2]), sgr_lam=sgr_lam,
                prograde=prograde, mw_counts=mw['counts'], nmw_stars=len(stars[1]), nmw_halo=len(halo[1]),
                nlmc=len(lmc['snap'][1]), nsgr=len(m), nsgr_stars=sgr['nstars'], halo_ini=mw['halo_ini'],
                times=dict(mw=mw['times'], lmc=lmc['times'], sgr=sgr['times']), wall=time.time() - t0,
                omp_threads=os.environ.get('OMP_NUM_THREADS'))
    json.dump(info, open(os.path.join(d, 'sample.json'), 'w'), indent=1)
    print('%s: MW %d+%d, LMC %d, Sgr %d (%d stars), %.0f s' % (tag, info['nmw_stars'], info['nmw_halo'],
          info['nlmc'], info['nsgr'], info['nsgr_stars'], info['wall']), flush=True)
    return info


def place(tag, theta, name, ics=ICS):
    """Initial snapshot ics/tag/name.nemo (t=-3): MW at rest at the origin, LMC and Sgr model origins moved to
    theta = (LMC x, y, z, vx, vy, vz, Sgr x, y, z, vx, vy, vz)."""
    d = os.path.join(ics, tag)
    info = json.load(open(os.path.join(d, 'sample.json')))
    parts, ranges, i = [], {}, 0
    for j, c in enumerate(('mw', 'lmc', 'sgr')):
        xv, m = agama.readSnapshot(os.path.join(d, c + '.nemo'))
        if c != 'mw':
            xv = xv + np.asarray(theta)[6 * (j - 1):6 * j]
        parts.append((xv, m))
        ranges[c] = [i, i + len(m)]
        i += len(m)
    tmp, f = os.path.join(d, name + '_t0.nemo'), os.path.join(d, name + '.nemo')
    _write(tmp, np.vstack([p[0] for p in parts]), np.hstack([p[1] for p in parts]))
    if os.path.exists(f):
        os.remove(f)
    vi._nemo('s2s %s %s time=%g' % (tmp, f, T_START))
    os.remove(tmp)
    json.dump(dict(time=T_START, components=ranges, sample=tag, theta=list(map(float, theta)),
                   nmw_stars=info['nmw_stars'], nsgr_stars=info['nsgr_stars'], sgr_lam=info['sgr_lam'],
                   prograde=info['prograde']), open(os.path.join(d, name + '.json'), 'w'), indent=1)
    print('%s: %d particles' % (f, i), flush=True)
    return f
