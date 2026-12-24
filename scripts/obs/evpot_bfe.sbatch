#!/bin/bash
# Time-evolving BFE potentials of run A (or EVPOT_RUN=B in the environment; scripts/evpot_bfe.py): expansions of
# configuration CONFIG at snapshots.
# Submit:  sbatch --array=0-768%32 ~/projects/glossary/scripts/obs/evpot_bfe.sbatch CONFIG          (task i: snapshot i)
#          sbatch ~/projects/glossary/scripts/obs/evpot_bfe.sbatch CONFIG "K1 K2 ..."            (listed snapshots)
#
#SBATCH --job-name=evpot-bfe
#SBATCH --partition=obs
#SBATCH --nodelist=obs-2026-001
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=12G
#SBATCH --time=24:00:00
#SBATCH --output=%x-%A_%a.log

set -euo pipefail
CONFIG=${1:?configuration name}
KS=${2:-${SLURM_ARRAY_TASK_ID:?array job or snapshot list}}
echo "[$(date +%H:%M:%S)] node $(hostname), run ${EVPOT_RUN:-A}, config $CONFIG, snapshots $KS"
cd "$HOME/projects/glossary/scripts"
OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK /usr/bin/time -v "$HOME/projects/python/nbody-env/bin/python" -u -c "
import evpot_bfe as eb
for k in [int(x) for x in '$KS'.split()]:
    eb.build('$CONFIG', k)
" 2>&1 | grep -v Forcing
echo "[$(date +%H:%M:%S)] done"
