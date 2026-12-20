# Replaying service measurements and taking new ones

The default audit.py command at the artifact root recomputes the reported service results from 1,940,634 recorded requests. It requires no server. For new measurements use a dedicated native x86-64 Linux node with eight physical cores on one NUMA node, sufficient memory (64 GB recommended), numactl, access to procfs and at least 25 GB free for the service inputs and results. Rebuild all main arms on the compatible construction host first. Keep the run workspace outside the artifact. Use CPython 3.12 on the service host.

~~~sh
python -B service/stage.py ../bench
python -B ../generated/main/driver/scnet.py ../generated/main/job --dest ../bench/data
~~~

The second command validates all 28 byte streams including three sets of ordered reference results. It refuses any index drift. If hosts differ, stage the programs and materialize the data on the build host, then move the new bench directory intact to the measurement machine. On Linux create a fresh environment and install the pinned binary wheels specified in service/requirements.txt from PyPI. The reference platform is x86-64 Linux with glibc 2.28 or later. Use pip with --no-deps, --require-hashes and --only-binary=:all: and the supplied list. Check the runtime before starting a long job.

~~~sh
python -B ../bench/launch.py
numactl --physcpubind=0-7 --membind=0 python -B ../bench/launch.py --measure
~~~

Replace the example CPU list and node number with the eight allocated cores and their common NUMA node. Use an authorized exclusive allocation and record host, OS, frequency policy and time of use. The runtime check only imports dependencies and checks the program inventory and grid. It does not verify exclusive access. The measurement option runs the full workload and requires a new results directory. Allow multiple hours. The independent adapter records actual affinity, CPU policies and memory binding. It does not submit to a scheduler or claim an original cluster allocation.

The preserved site programs under study/upstream/scnet8 include scheduler-specific settings and assumptions. The standalone adapter uses the same numerical kernels, measurement loop, schedule and decisions. It replaces the cluster-specific placement check, interpreter launcher, job label, and summary checks for CPU numbers and frequency policy. New results live in bench/independent-results. Inspect host.json, placement_end.json, summary/verified.json, summary/archive_comparison.csv and summary/scnet8.json. Investigate any mismatched IDs. Compare latency and throughput within a host, with the hardware differences disclosed. The adapter has no historical timing targets to pass.
