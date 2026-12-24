"""
Maps of the acceleration field of run A and of a BFE model's errors on the slice grids (evpot_truth.SLICES: planes
xy, xz, yz through the MW centre, +-25 and +-150 kpc), at the snapshots evpot_truth.SLICE_SNAPS.

Columns: |a| of the reference (tree forces from all particles, (km/s)/Myr) with in-plane arrows; the model's raw
error |M - R| / |R|; the reference's particle noise |R_even - R_odd| / 2|R|; the model's particle noise
|M_even - M_odd| / 2|R|; the cross-half excess e2 = (|M_e - R_o|^2 + |M_o - R_e|^2)/2 - |R_e - R_o|^2/2
- |M_e - M_o|^2/4, per pixel, unsmoothed, shown as sign(e2) sqrt|e2| (evpot_bfe.errors: bias + model noise). Over
many independent particle realisations its mean would be bias^2 + model noise^2 of the full-sample model; in one
realisation each pixel is a single noisy draw that scatters about that value (either sign) by roughly the reference
noise, so only regions consistently positive mark model error. Rows: the three planes. Marked: MW centre (+), Sun (*), LMC and Sgr centres (o) projected.

    import evpot_maps as em
    em.fetch('v21')                         # rsync slice files from obshpc
    em.plot('v21', k, L)                    # -> plots/evpot_<config>_maps_k<k>_<L>kpc.png
"""
import os
import subprocess
import numpy as np
import evpot_truth as et

ROOT = '/home/ana/projects/glossary'
ACC_UNIT = 1.0227e-3                 # (km/s)^2/kpc -> (km/s)/Myr
SUN = np.array([-8.1, 0., 0.])       # V21's Galactocentric frame


def fetch(config, snaps=et.SLICE_SNAPS):
    os.makedirs(os.path.join(et.LOCAL, 'slices'), exist_ok=True)
    files = ['snap%03d.npz' % k for k in snaps] + ['%s_snap%03d.npz' % (config, k) for k in snaps]
    subprocess.run(['rsync', '-a'] + ['obs:%s/slices/%s' % (et.OUT, f) for f in files] +
                   [os.path.join(et.LOCAL, 'slices') + '/'], check=True)
    subprocess.run(['rsync', '-a', 'obs:%s/centres_dense.npz' % et.OUT, et.LOCAL + '/'], check=True)


def _local(run=None):
    """Local ground-truth directory of run (evpot_truth.RUNS key; None: the EVPOT_RUN one)."""
    return et.LOCAL if run is None else os.path.join(os.path.dirname(et.LOCAL), et.RUNS[run][0])


def _load(config, k, run=None):
    r = np.load(os.path.join(_local(run), 'slices', 'snap%03d.npz' % k))
    m = np.load(os.path.join(_local(run), 'slices', '%s_snap%03d.npz' % (config, k)))
    return r, m


def maps(config, k, run=None):
    """Per slice: dict of 2-d maps (n, n) keyed as in the module docstring."""
    r, m = _load(config, k, run)
    out, i0 = [], 0
    for plane, L, n, x in et.slice_points():
        sl = slice(i0, i0 + n * n)
        i0 += n * n
        R, Re, Ro = r['acc_all'][sl], r['acc_even'][sl], r['acc_odd'][sl]
        M, Me, Mo = m['model_all'][sl], m['model_even'][sl], m['model_odd'][sl]
        n2 = np.sum(R**2, axis=1)
        sq = lambda a, b: np.sum((a - b)**2, axis=1) / n2
        rr, mm = sq(Re, Ro), sq(Me, Mo)
        e2 = (sq(Me, Ro) + sq(Mo, Re)) / 2 - rr / 2 - mm / 2 + mm / 4       # bias^2 + full-sample model noise^2
        sh = lambda a: a.reshape(n, n)
        i, j = {'xy': (0, 1), 'xz': (0, 2), 'yz': (1, 2)}[plane]
        out.append(dict(plane=plane, L=L, n=n, axes=(i, j), amag=sh(np.sqrt(n2)) * ACC_UNIT,
                        ain=(sh(R[:, i]), sh(R[:, j])), raw=sh(np.sqrt(sq(M, R))), rnoise=sh(np.sqrt(rr) / 2),
                        mnoise=sh(np.sqrt(mm) / 2),
                        cross=sh(np.sign(e2) * np.sqrt(np.abs(e2)))))
    return out


def plot(config, k, L, fname=None, vmin=1e-4, vmax=1e-1):
    import matplotlib.pyplot as plt
    from matplotlib.colors import LogNorm, SymLogNorm
    cen = np.load(os.path.join(et.LOCAL, 'centres_dense.npz'))
    t = cen['times'][k]
    rel = {b: cen[b][k, :3] - cen['mw'][k, :3] for b in ('lmc', 'sgr')}
    sl = [s for s in maps(config, k) if s['L'] == L]
    cols = (('amag', '|a| [(km/s)/Myr]'), ('raw', 'raw error |M-R|/|R|'), ('rnoise', 'reference noise'),
            ('mnoise', 'model noise'), ('cross', 'cross-half excess'))
    # square panels, each with a colorbar of the panel's height drawn in an inset axis; spacing set explicitly
    fig, axs = plt.subplots(len(sl), len(cols), figsize=(4.3 * len(cols), 3.5 * len(sl)))
    fig.subplots_adjust(left=0.05, right=0.95, bottom=0.08, top=0.98, wspace=0.62, hspace=0.3)
    lab = 'xyz'
    for row, s in zip(axs, sl):
        ext = (-L, L, -L, L)
        i, j = s['axes']
        for ax, (key, clab) in zip(row, cols):
            if key == 'amag':
                im = ax.imshow(s['amag'], origin='lower', extent=ext, norm=LogNorm())
                st = max(s['n'] // 20, 1)
                u = np.linspace(-L, L, s['n'])[::st]
                ax.quiver(u, u, s['ain'][0][::st, ::st] / np.hypot(*s['ain'])[::st, ::st],
                          s['ain'][1][::st, ::st] / np.hypot(*s['ain'])[::st, ::st], color='w', alpha=0.4,
                          scale=40, width=0.003)
            elif key == 'cross':
                im = ax.imshow(s[key], origin='lower', extent=ext, cmap='RdBu_r',
                               norm=SymLogNorm(linthresh=1e-3, vmin=-vmax, vmax=vmax))
            else:
                im = ax.imshow(np.clip(s[key], vmin, None), origin='lower', extent=ext, norm=LogNorm(vmin, vmax),
                               cmap='magma')
            fig.colorbar(im, cax=ax.inset_axes([1.04, 0., 0.06, 1.]), label=clab)
            ax.plot(0, 0, 'c+', ms=8)
            if s['plane'] in ('xy', 'xz'):
                ax.plot(SUN[i], SUN[j], 'c*', ms=8)
            for b in ('lmc', 'sgr'):
                p = rel[b]
                if abs(p[i]) < L and abs(p[j]) < L:
                    ax.plot(p[i], p[j], 'o', mfc='none', mec='c', ms=9)
                    ax.text(p[i], p[j], ' ' + b.upper() if b == 'lmc' else ' Sgr', color='c', fontsize=8)
            ax.set_xlabel('%s [kpc]' % lab[i])
            if key == 'amag':
                ax.set_ylabel('%s [kpc]' % lab[j])
    axs[0, 0].text(0.03, 0.95, 't = %.2f Gyr' % (t * 0.9778), transform=axs[0, 0].transAxes, color='w', va='top')
    fname = fname or os.path.join(ROOT, 'plots', '%s_%s_maps_k%03d_%gkpc.png' % (et.PLOT_PREFIX, config, k, L))
    plt.savefig(fname, dpi=200)
    plt.close(fig)
    return fname


SHELLS = ((0.5, 2.), (2., 5.), (5., 10.), (10., 25.), (25., 50.), (50., 100.), (100., 150.))


def shell_metrics(config, k, shells=SHELLS, run=None):
    """Per spherical shell about the MW centre (pixels of all three planes; the +-25 kpc maps inside 25 kpc, the
    +-150 kpc maps outside): rms raw error, rms reference noise, rms model noise, and the mean cross-half excess
    (signed sqrt of the mean e2: its expectation is bias^2 + model noise^2 of the full-sample model; the mean over
    correlated pixels is unbiased, its scatter unmeasured). All relative to |a_ref|. Returns dict key -> array."""
    out = {key: [] for key in ('raw', 'rnoise', 'mnoise', 'cross')}
    sl = maps(config, k, run)
    for a, b in shells:
        L = 25. if b <= 25. else 150.
        vals = {key: [] for key in out}
        for s in sl:
            if s['L'] != L:
                continue
            u = np.linspace(-L, L, s['n'])
            A, B = np.meshgrid(u, u)
            m = (np.hypot(A, B) > a) & (np.hypot(A, B) < b)
            for key in out:
                v = s[key][m]
                vals[key].append(np.sign(v) * v**2 if key == 'cross' else v**2)
        for key in out:
            mu = np.mean(np.concatenate(vals[key]))
            out[key].append(np.sign(mu) * np.sqrt(abs(mu)))
    return {key: np.array(v) for key, v in out.items()}


def plot_orders(k=768, orders=(2, 4, 6, 8, 12), base='v21', fname=None):
    """Shell metrics vs expansion order (variants <base>-o<n> from evpot_jobs/order_t0.py)."""
    import matplotlib.pyplot as plt
    res = {n: shell_metrics('%s-o%d' % (base, n), k) for n in orders}
    fig, axs = plt.subplots(1, 3, figsize=(13, 4), constrained_layout=True)
    mid = [np.sqrt(a * b) for a, b in SHELLS]
    for ax, key, lab in zip(axs, ('raw', 'mnoise', 'cross'),
                            ('raw error |M-R|/|R| (rms)', 'model noise (rms)', 'cross-half excess (mean, signed)')):
        for n in orders:
            ax.plot(mid, 100 * res[n][key], 'o-', label='l, m $\\leq$ %d' % n)
        if key == 'raw':
            ax.plot(mid, 100 * res[orders[0]]['rnoise'], 'k--', label='reference noise')
        ax.set_xscale('log')
        ax.set_yscale('symlog' if key == 'cross' else 'log', **({'linthresh': 0.03} if key == 'cross' else {}))
        ax.set_xlabel('r [kpc]')
        ax.set_ylabel(lab + ' [%]')
    axs[0].legend(fontsize=8)
    fname = fname or os.path.join(ROOT, 'plots', '%s_%s_orders_k%03d.png' % (et.PLOT_PREFIX, base, k))
    plt.savefig(fname, dpi=200)
    plt.close(fig)
    return fname, res


def plot_runs(snaps=dict(A=768, B=24), configs=('v21', 'v21-o4', 'v21-o8', 'v21-o12'), fname=None):
    """Shell metrics of the same configurations in different runs at the same time (default t = 0: A's snapshot 768,
    B's 24): A has run 7's particle number, B twice as many (an independent realisation). Particle noise alone would
    fall by sqrt(2) from A to B (dotted: A / sqrt(2))."""
    import matplotlib.pyplot as plt
    res = {(run, c): shell_metrics(c, k, run=run) for run, k in snaps.items() for c in configs}
    fig, axs = plt.subplots(1, 3, figsize=(13, 4), constrained_layout=True)
    mid = [np.sqrt(a * b) for a, b in SHELLS]
    ls = dict(zip(snaps, ('-', '--', ':')))
    for ax, key, lab in zip(axs, ('raw', 'mnoise', 'cross'),
                            ('raw error |M-R|/|R| (rms)', 'model noise (rms)', 'cross-half excess (mean, signed)')):
        for i, c in enumerate(configs):
            for run in snaps:
                ax.plot(mid, 100 * res[run, c][key], ls[run], marker='o', ms=3, color='C%d' % i,
                        label='%s, %s' % (run, c))
            if key == 'mnoise':
                ax.plot(mid, 100 * res[list(snaps)[0], c][key] / np.sqrt(2), ':', color='C%d' % i, lw=1)
        if key == 'raw':
            for run in snaps:
                ax.plot(mid, 100 * res[run, configs[0]]['rnoise'], ls[run], color='k', lw=1,
                        label='%s reference noise' % run)
        ax.set_xscale('log')
        ax.set_yscale('symlog' if key == 'cross' else 'log', **({'linthresh': 0.03} if key == 'cross' else {}))
        ax.set_xlabel('r [kpc]')
        ax.set_ylabel(lab + ' [%]')
    axs[0].legend(fontsize=7, ncol=2)
    fname = fname or os.path.join(ROOT, 'plots', 'evpot_runs_%s_shells.png' % '_'.join('%s%d' % kv for kv in snaps.items()))
    plt.savefig(fname, dpi=200)
    plt.close(fig)
    return fname, res
