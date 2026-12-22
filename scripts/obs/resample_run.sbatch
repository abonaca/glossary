#!/bin/bash
# Run a tuning run's LMC and Sgr start values (theta) with a resampled MW, LMC and Sgr (scripts/v21_resample.py):
# places ics/TAG (built by resample_build.sbatch) at theta of round ROUND run RUN (v21_tune.run_theta) as
# OUT/ics.nemo (ics.json: component ranges, star counts, theta; also kept as ics/TAG/rRRrunNN.json) and evolves it from t=-3 to 0 with the
# tuning runs' gyrfalcON settings, writing a snapshot every STEP (default 1/8, as the tuning runs).
# PLACE=com (default): every galaxy (MW, LMC, Sgr) shifted so its centre of mass equals the tuning run's
#   (v21_resample.run_com), so the run starts with exactly the tuning run's bulk positions and velocities;
#   output /carnegie/nobackup/users/abonaca/v21_sim/adopted/rRRrunNN_TAG_com
# PLACE=origin: LMC and Sgr model origins at theta, MW at rest at the origin (R2's convention; the first B and C);
#   output .../adopted/rRRrunNN_TAG
# Submit:  sbatch ~/projects/glossary/scripts/obs/resample_run.sbatch TAG ROUND RUN [STEP] [PLACE]
#          e.g. sbatch ... x2_s3 20 7   (run B)      sbatch ... x1_s2 20 7   (run C)
#
#SBATCH --job-name=resample-run
#SBATCH --partition=obs
#SBATCH --nodelist=obs-2026-001
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=16G
#SBATCH --time=48:00:00
#SBATCH --output=%x-%j.log

set -euo pipefail
TAG=${1:?sample tag, e.g. x2_s3}
ROUND=${2:?round number}
RUN=${3:?run number}
STEP=${4:-0.125}
PLACE=${5:-com}
V=/carnegie/nobackup/users/abonaca/v21_sim
NAME=$(printf "r%02drun%02d" "$ROUND" "$RUN")
case "$PLACE" in
    com) NAME="${NAME}_com"; COM="vr.run_com($ROUND, $RUN)" ;;
    origin) COM=None ;;
    *) echo "PLACE must be com or origin"; exit 1 ;;
esac
D="$V/adopted/$(printf "r%02drun%02d" "$ROUND" "$RUN")_${TAG}"
if [ "$PLACE" = com ]; then D="${D}_com"; fi
say() { echo "[$(date +%H:%M:%S)] $*"; }

say "node $(hostname), job ${SLURM_JOB_ID}, sample $TAG, theta of round $ROUND run $RUN, output $D, step $STEP, placement $PLACE"
mkdir -p "$D"
[ -e "$D/evol.nemo" ] && { say "$D/evol.nemo exists; move it away first"; exit 1; }
cd "$HOME/projects/glossary/scripts"
OMP_NUM_THREADS=1 "$HOME/projects/python/nbody-env/bin/python" -u -c "
import v21_resample as vr, v21_tune as vt
vr.place('$TAG', vt.run_theta($ROUND, $RUN), '$NAME', com=$COM)
"
mv "$V/ics/$TAG/$NAME.nemo" "$D/ics.nemo"
cp -p "$V/ics/$TAG/$NAME.json" "$D/ics.json"
cp -p "$V/ics/$TAG/sample.json" "$D/sample.json"
set +u; source "$HOME/projects/python/nemo/nemo_start.sh"; set -u
say "gyrfalcON $TAG at round $ROUND run $RUN, step $STEP"
/usr/bin/time -v gyrfalcON "$D/ics.nemo" "$D/evol.nemo" tstop=0 step=$STEP logfile="$D/evol.log" \
    eps=0.1 kmax=8 Nlev=3 fea=0.2 2> "$D/evol.time"
grep -E "Maximum resident|Elapsed" "$D/evol.time"
say "done"
