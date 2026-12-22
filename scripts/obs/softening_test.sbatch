#!/bin/bash
# Force error vs softening (tune_analysis/softening.py run_grid): getgravity at the test points of targets.npz /
# sinks.nemo (made locally by softening.make_targets, copied to OUT_OBS) for every source in SOURCES (R2 at 1/4, 1/2
# and 1x; the run C and run B samples of v21_resample placed as R2) and every eps.
# Submit after the resample_build jobs:  sbatch --dependency=afterok:JOB_B:JOB_C ~/projects/glossary/scripts/obs/softening_test.sbatch
#
#SBATCH --job-name=softening
#SBATCH --partition=obs
#SBATCH --nodelist=obs-2026-001
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=03:00:00
#SBATCH --output=%x-%j.log

set -euo pipefail
echo "[$(date +%H:%M:%S)] node $(hostname), job $SLURM_JOB_ID"
set +u; source "$HOME/projects/python/nemo/nemo_start.sh"; set -u
cd "$HOME/projects/glossary/scripts/tune_analysis"
OMP_NUM_THREADS=1 "$HOME/projects/python/nbody-env/bin/python" -u -c "
import softening
softening.run_grid()
"
echo "[$(date +%H:%M:%S)] done"
