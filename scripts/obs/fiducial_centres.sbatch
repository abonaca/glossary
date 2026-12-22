#!/bin/bash
# Centres of the fiducial test runs A-D (scripts/tune_analysis/fiducial_tests.py) -> <run dir>/centres.npz.
# Submit:  sbatch --array=0-N ~/projects/glossary/scripts/obs/fiducial_centres.sbatch NAME0 ... NAMEN
#          (names of fiducial_tests.RUNS, e.g. --array=0-3 ... A B0 C0 D)
#
#SBATCH --job-name=fiducial-centres
#SBATCH --partition=obs
#SBATCH --nodelist=obs-2026-001
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=16G
#SBATCH --time=12:00:00
#SBATCH --output=%x-%A_%a.log

set -euo pipefail
NAMES=("$@")
NAME=${NAMES[${SLURM_ARRAY_TASK_ID:?submit as an array job}]}
echo "[$(date +%H:%M:%S)] node $(hostname), run $NAME"
set +u; source "$HOME/projects/python/nemo/nemo_start.sh"; set -u
cd "$HOME/projects/glossary/scripts/tune_analysis"
OMP_NUM_THREADS=1 /usr/bin/time -v "$HOME/projects/python/nbody-env/bin/python" -u -c "
import fiducial_tests as ft
ft.centres('$NAME')
"
echo "[$(date +%H:%M:%S)] done"
