#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
mode="${1:-check}"
out="${2:-runs/$mode}"
py="${PYTHON:-python3.12}"
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1
export OMP_NUM_THREADS=1 OMP_DYNAMIC=FALSE OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 BLIS_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1 MPLBACKEND=Agg
export MPLCONFIGDIR="$PWD/.mpl"
export TMPDIR="$PWD/temp"
mkdir -p "$TMPDIR" "$MPLCONFIGDIR"
"$py" -I -B setup_offline.py
export PYTHONPATH="$PWD/linux_deps"
case "$mode" in
check)
    "$py" -B -c "import bench,matplotlib;print('Host',bench.host()['kernel'],len(bench.topology()),bench.faiss.get_compile_options());print('Plot',matplotlib.__version__)"
    "$py" -B host_setup.py test
    "$py" -B smoke.py
    exit 0;;
server)
    test "${RQ3_EXCLUSIVE:-}" = yes || { echo 'Confirm dedicated-host reservation before running server profile.' >&2; exit 2; }
    command -v numactl >/dev/null
    run=("$py" -B -u host_setup.py "$out");;
local) run=("$py" -B -u bench.py local "$out");;
report)
    "$py" -B analyze.py "$out"
    "$py" -B verify.py "$out"
    "$py" -B figures.py "$out"
"$py" -B report.py "$out"
    exit 0;;
*) echo "Use check, local, server, or report" >&2; exit 2;;
esac
mkdir -p "$out"
test ! -f "$out/complete.json" || { echo 'Existing run complete. Use report or a fresh output path.'; exit 2; }
"${run[@]}" 2>&1 | tee -a "$out/run.log"
"$py" -B analyze.py "$out"
"$py" -B verify.py "$out"
"$py" -B figures.py "$out"
"$py" -B report.py "$out"

