#!/bin/bash
set -euo pipefail
umask 077
export LC_ALL=C
: "${SLURM_JOB_ID:?Only run as a Slurm job}"
[[ "$SLURM_JOB_ID" =~ ^[0-9]+$ && "${SLURM_JOB_PARTITION:-}" = cdhctest && "${SLURM_CPUS_ON_NODE:-}" = 32 ]] || { echo 'Check the partition and allocated CPUs'; exit 2; }
cd "$(dirname "$0")"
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
printf '%s\n' "$SLURM_JOB_ID" > smoke.ok
