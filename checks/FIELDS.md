# Retrieval quality

In quality.npz, cal_BUILD_SETTING arrays contain the exact top-five hit count per calibration question (358 elements). H denotes hnswlib 0.8.0. P denotes the archived, refined Faiss IVF-PQ setting from that build. Match on calibration counts only. Both recalls must be within 96.5% to 98.5%, at most one percentage point apart. Minimize the absolute difference, then the distance of the midpoint from the band center, then search depth, probes and shortlist size. All three builds select H256 and P128x400.

The eval_BUILD_SETTING arrays have 2,000 rows in the same order for every build and seven binary columns. The first two record complete coverage at 15 before and after restoring the exact first neighbor. The remaining five indicate whether exact ranks one through five occur in the native five. Compute the paired difference for each question and average over builds before resampling 2,000 questions with replacement 10,000 times. The paired percentile intervals condition on the selected settings and the measured graphs.

This is a quality comparison on reused questions. Both graphs use inner product, M = 32, efConstruction = 200, 12 insertion threads and batches of 50,000, with the original E permutations for builds 11, 23 and 37. Input order and parameters do not determine identical edges. No hnswlib latency was used.

## Service

In service.npz, HOST_SETTING_WORKERS_ROUND arrays contain start and completion times in integer nanoseconds relative to the earliest start in each run. Each has 358 calibration rows followed by 2,000 evaluation rows. The 358 warm-up calls are excluded. Use only evaluation rows. Compute a linearly interpolated 95th percentile of elapsed times per round and take the median of five such percentiles for each setting. Subtract refined from graph medians. Throughput uses the whole evaluation time span of each round. We take the median of five throughputs. The two indexes share the same build 11, queries and expansion across hosts.

The full_SETTING arrays contain 2,000 complete-coverage indicators per fixed configuration. The equal_SETTING_WORKERS_ROUND arrays record equality of the ordered candidate and expanded IDs to the reference on each Ryzen request. These flags reproduce the agreement tally. They do not independently validate the original IDs. Query IDs, returned passage IDs, absolute clocks, account details and host logs are omitted.

The SCNet Hygon results come from the full selection experiment. The Ryzen check used an exclusive Ryzen 7 9700X with eight physical cores on one NUMA node, Ubuntu 24.04, Linux 6.8 and the performance governor, after RAID synchronization. One read-only SSH progress check occurred during measurement. The governor allows clock variation. Each randomized round used four fixed configurations and four worker counts. We made no new budget selections. No cross-host causal attribution or comparison of resident memory follows from this check.
