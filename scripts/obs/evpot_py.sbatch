#!/bin/bash
# Run a python snippet from scripts/ on obs-2026-001 (evpot analysis tests that are too heavy for the login node).
# Submit:  sbatch [--cpus-per-task=N] [--mem=XG] ~/projects/glossary/scripts/obs/evpot_py.sbatch PYFILE [ARGS]
#          PYFILE: a script in ~/projects/glossary/scripts/evpot_jobs/ (committed, so every test is reproducible)
#
#SBATCH --job-name=evpot-py
#SBATCH --partition=obs
#SBATCH --nodelist=obs-2026-001
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --time=24:00:00
#SBATCH --output=%x-%j.log

set -euo pipefail
F=${1:?script in scripts/evpot_jobs}; shift
echo "[$(date +%H:%M:%S)] node $(hostname), $F"
cd "$HOME/projects/glossary/scripts"
OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK /usr/bin/time -v "$HOME/projects/python/nbody-env/bin/python" -u "evpot_jobs/$F" "$@" 2>&1 | grep --line-buffered -v Forcing
echo "[$(date +%H:%M:%S)] done"
