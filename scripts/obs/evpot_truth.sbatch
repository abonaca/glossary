#!/bin/bash
# Ground truth for time-evolving potential models from run A (scripts/evpot_truth.py).
# Submit:  sbatch ~/projects/glossary/scripts/obs/evpot_truth.sbatch centres
#          sbatch --array=0-768%32 ~/projects/glossary/scripts/obs/evpot_truth.sbatch forces   (task i: evpot_truth.SNAPS[i])
#          sbatch --array=0-4 ~/projects/glossary/scripts/obs/evpot_truth.sbatch slices         (task i: evpot_truth.SLICE_SNAPS[i])
#
#SBATCH --job-name=evpot-truth
#SBATCH --partition=obs
#SBATCH --nodelist=obs-2026-001
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=12G
#SBATCH --time=12:00:00
#SBATCH --output=%x-%A_%a.log

set -euo pipefail
MODE=${1:?centres or forces}
echo "[$(date +%H:%M:%S)] node $(hostname), mode $MODE, task ${SLURM_ARRAY_TASK_ID:-none}"
set +u; source "$HOME/projects/python/nemo/nemo_start.sh"; set -u
cd "$HOME/projects/glossary/scripts"
case "$MODE" in
    centres) CMD="et.centres()" ;;
    slices) mkdir -p /carnegie/nobackup/users/abonaca/v21_sim/evpot/r20run07/slices
            CMD="et.slice_forces(int(et.SLICE_SNAPS[${SLURM_ARRAY_TASK_ID:?array job}]))" ;;
    forces) mkdir -p /carnegie/nobackup/users/abonaca/v21_sim/evpot/r20run07/forces
            CMD="et.forces(int(et.SNAPS[${SLURM_ARRAY_TASK_ID:?array job}]))" ;;
    *) echo "unknown mode $MODE"; exit 1 ;;
esac
OMP_NUM_THREADS=1 /usr/bin/time -v "$HOME/projects/python/nbody-env/bin/python" -u -c "
import evpot_truth as et
$CMD
"
echo "[$(date +%H:%M:%S)] done"
