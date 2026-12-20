# Implementation and host checks

From the extracted artifact root run `python -B checks/replay.py` with Python 3.11+ and NumPy 2.4.6. This recomputes the hnswlib comparison in Section 3.4 and all 16 latency differences in Table 5, including the paired quality intervals and throughput comparison in Section 5.5. The top-level audit runs this check as well. [Fields and interpretation](FIELDS.md) describes the arrays. No model, server or network access is needed for this replay.

On the three measured builds the hnswlib coverage difference was −1.50 percentage points. The Recall@5 interval includes zero. The two machines changed latency order for different pairs. With eight workers P64×200 covered 50 more questions than E128 on each host. It had lower throughput on Hygon and higher throughput on Ryzen. The budget choices were made on Hygon only.

## Fresh hnswlib quality run

Complete the main run in [GUIDE.md](../GUIDE.md) through three-build verification. Use Python 3.11 or later, NumPy 2.4.6 and a Linux x86-64 system with g++, OpenMP, 12 available threads and sufficient memory for the 1M graph. Run from the artifact root. The example first downloads the upstream source distribution from PyPI. To work offline, supply the same checked archive. Do not add these dependencies to the release directory.

~~~sh
mkdir -p ../deps
python -m pip download --no-deps --no-binary=:all: --dest ../deps hnswlib==0.8.0
echo "cb6d037eedebb34a7134e7dc78966441dfd04c9cf5ee93911be911ced951c44c  ../deps/hnswlib-0.8.0.tar.gz" | sha256sum -c -
tar -xf ../deps/hnswlib-0.8.0.tar.gz -C ../deps hnswlib-0.8.0/hnswlib
python -B checks/quality.py ../generated/main/job ../quality-run --include ../deps/hnswlib-0.8.0
~~~

The driver checks the regenerated FP32 document and query arrays, exact first five IDs, label and graph files, each build's permutation and seven upstream header hashes. It compiles graph.cpp and runs builds 11, 23 and 37 sequentially. Native top-five search uses depths 16, 24, 32, 48, 64, 96, 128, 256, 512, 1024 and 2048. Keep the existing four refined settings from the corresponding Faiss build. The original E graph at depth 256 and the four refined settings act as controls for ordered native and restored paths. Exact references come from exhaustive FP64 accumulation. Both the replacement and the refined index use the same title graph and first-neighbor restoration.

Read sBUILD/selection.json for calibration matches in the 90–93%, 94–96% and 96.5–98.5% bands and the two fixed comparisons. The high band is the endpoint in the paper. Unmatched cells remain empty. The first 358 rows calibrate. Rows 1558 to 3557 evaluate, using zero-based indexing. Each scores.npz matrix records hit count, annotated first hit, original and repaired coverage, five rank hits, five annotated rank hits and strict first hit. To rescore your locally generated native IDs, run the same command with a fresh output directory, replacing the include option and its path with `--rescore ../quality-run`. Keep outputs private. Concurrent insertion can change the graph and estimates. The reference measurements in quality.npz are used for offline replay, not as fresh hnswlib targets.

## Fresh second-host run

Generate the service data following [service/README.md](../service/README.md) through the 28-file materialization step. On the measurement host, use its pinned Linux x86-64 CPython 3.12 environment and numactl. Use a dedicated physical machine with AVX2, Linux kernel 5 or newer, eight physical cores in one NUMA domain, at least 32 GiB of memory recommended and no competing experiments. The second-host check excludes the original Hygon platform. If moving files, only the seven entries in the service field of pins.json are needed from the generated bench/data directory. Stage on the destination host. The resulting runner records the absolute data directory locally.

~~~sh
export FAISS_OPT_LEVEL=AVX2
unset RQ3_SCNET_NODES
python -B checks/stage.py ../bench/data ../second-host
python -B ../second-host/repeat.py check
python -B ../second-host/repeat.py probe
~~~

Read the NUMA domain and CPU list from probe. Check physical exclusivity, quotas, frequency policy and storage activity independently. Replace the example values below with the reported node and cores. Run once per fresh directory with exclusive access. The commands do not provision servers or alter frequency settings.

~~~sh
P0_EXCLUSIVE=yes numactl --physcpubind=0-7 --membind=0 python -B ../second-host/repeat.py run
python -B ../second-host/repeat.py verify
~~~

Inspect observations/audit.json, summary.csv, host.json and finish.json in the staged directory. Each round shuffles the 16 settings with Python random seed 17122027, continuing the same generator across rounds. Query order uses the benchmark schedule plus the zero-based round index. Each worker runs one numerical thread. Both services stay resident with one active setting at a time. The timing path runs from precomputed vector to final IDs. Reuse the original Faiss kernels and process code. The public adapter compares SHA-256 of the ordered 2,358 by 20 little-endian int32 results in query order with the reference for each setting. This checks the same order without publishing the raw lists. The actual measurement checked each request individually. A digest mismatch fails the new run. A successful run cannot certify exclusivity by itself.

For a local Linux functional test only, replace probe and the measurement commands with `python -B ../second-host/repeat.py local` and then `python -B ../second-host/repeat.py test`. This runs one round per setting and worker count. Its results are ineligible for the host comparison. Do not interpret smoke-test timings as service results. Timing, topology and frequency logs from any local run may identify the machine. Do not publish the generated directory.
