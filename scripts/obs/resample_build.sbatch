#!/bin/bash
# New MW, LMC and Sgr samples for the fiducial's resolution / sampling tests (scripts/v21_resample.py): prograde MW disc,
# Sgr at the adopted size (lam = 1.03), stored in model frames under v21_sim/ics/TAG, then placed as R2 (V21's t=-3
# centres) into TAG/v21.nemo for the softening test.
# Submit:  sbatch ~/projects/glossary/scripts/obs/resample_build.sbatch TAG SCALE SEED_MW SEED_LMC SEED_SGR
#          e.g. ... x2_s3 2 3 3 44   (run B: 2x orbits and particles)
#               ... x1_s2 1 2 2 43   (run C: 1x, new seeds)
#
#SBATCH --job-name=resample
#SBATCH --partition=obs
#SBATCH --nodelist=obs-2026-001
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=24:00:00
#SBATCH --output=%x-%j.log

set -euo pipefail
TAG=${1:?tag}; SCALE=${2:?scale}; SMW=${3:?mw seed}; SLMC=${4:?lmc seed}; SSGR=${5:?sgr seed}
echo "[$(date +%H:%M:%S)] node $(hostname), job $SLURM_JOB_ID, $TAG: scale $SCALE, seeds $SMW $SLMC $SSGR"
set +u; source "$HOME/projects/python/nemo/nemo_start.sh"; set -u
cd "$HOME/projects/glossary/scripts"
OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK /usr/bin/time -v "$HOME/projects/python/nbody-env/bin/python" -u -c "
import v21_resample as vr, v21_tune as vt
vr.build_sample('$TAG', scale=$SCALE, seeds=($SMW, $SLMC, $SSGR))
vr.place('$TAG', vt.theta_v21(), 'v21')
"
echo "[$(date +%H:%M:%S)] done"
