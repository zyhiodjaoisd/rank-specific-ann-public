#!/bin/bash
#SBATCH --job-name=scnet8-grid
#SBATCH --partition=cdhctest
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --exclusive
#SBATCH --time=12:00:00
#SBATCH --output=rq3-scnet8-grid-%j.txt
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
[[ "${SCNET8_GRID_APPROVED:-}" == yes && -s smoke.ok && -d data && ! -f local_paths.json ]] || { echo "Separate approval, compatibility pass and verified data required"; exit 2; }
umask 077
export LC_ALL=C
: "${SLURM_JOB_ID:?Only run as a Slurm job}"
[[ "$SLURM_JOB_ID" =~ ^[0-9]+$ && "${SLURM_JOB_PARTITION:-}" = cdhctest && "${SLURM_CPUS_ON_NODE:-}" = 32 ]] || { echo 'Check the partition and allocated CPUs'; exit 2; }

export RQ3_SCNET_NODES="${SLURM_JOB_NUM_NODES:-${SLURM_NNODES:-0}}"
RQ3_ALLOCATION=$(scontrol show job -o "$SLURM_JOB_ID" | tr ' ' '\n' | grep -E '^(NumNodes|NumCPUs|OverSubscribe|Partition|TimeLimit|AllocTRES)=' | tr '\n' ' ')
export RQ3_ALLOCATION
echo "$RQ3_ALLOCATION"
[[ "$RQ3_SCNET_NODES" = 1 && "$RQ3_ALLOCATION" =~ OverSubscribe=(NO|EXCLUSIVE)[[:space:]] ]] || { echo 'Allocation incomplete. Stopping.'; exit 2; }
uname -r
getconf GNU_LIBC_VERSION
awk '/^(Cpus_allowed_list|Mems_allowed_list):/' /proc/self/status
sha256sum -c --quiet SHA256SUMS
mkdir -p .mpl temp
echo "Testing node 0 CPU + RAM placement"
binding=(numactl --physcpubind=0-7 --membind=0)
"${binding[@]}" /bin/true
"${binding[@]}" ./p312 -u setup_offline.py

"${binding[@]}" ./p312 -u mini.py cluster
out="runs/scnet8-$SLURM_JOB_ID"
mkdir -p runs
mkdir "$out"
for script in bench analyze verify summarize figures report; do
    if [[ "$script" == bench ]]; then
        "${binding[@]}" ./p312 -u bench.py scnet8 "$out"
    else
        "${binding[@]}" ./p312 -u "$script.py" "$out"
    fi
done
echo "Check complete. Keep $out and the scheduler record separately."
