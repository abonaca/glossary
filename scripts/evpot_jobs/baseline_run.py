"""Baseline 'v21' expansions of the run in EVPOT_RUN at the slice-map times t = -2, -1, -0.5, 0 (single-snapshot
models): slice maps (evpot_bfe.slice_eval, skipped with argument 'nomaps') and the errors at the test points
(evpot_bfe.summary). Compare A with B:  sbatch evpot_py.sbatch baseline_run.py nomaps;
EVPOT_RUN=B sbatch evpot_py.sbatch baseline_run.py"""
import sys
sys.path.insert(0, '.')
import evpot_bfe as eb
import evpot_truth as et

for k in et.SLICE_SNAPS[1:]:
    if 'nomaps' not in sys.argv[1:]:
        eb.slice_eval('v21', k)
    print('\nrun %s, snapshot %d (t = %.3f):' % (et.RUNID, k, -3 + 3 * k / (et.NSNAP - 1)), flush=True)
    eb.summary(eb.evaluate('v21', [k], [k]))
