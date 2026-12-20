# Numerical fields

Relative files are in evidence/. The study scripts define the comparison keys.

## Figure 3 and the original controls

`historical.npz` contains numerical outcomes for 800 original, 400 additional and 2,000 historical 2Wiki questions, in that order. H and P are Boolean matrices for native, first, remaining and all-rank repair in columns 0–3. The first two pools use the original H256 and P24x100 traces. The last pool uses its own fixed traces. The 2Wiki strict mask retains 1,204 rows. The first-pool flag marks HotpotQA. The tied flag is used only for the original no-tie sensitivity. The hits and supports tensors track five exact positions. The coverage matrix is keyed by the 12 methods in numeric.py.

Components are ordinal labels of connected groups sharing at least one annotated support, computed on the full 3,200 rows with separate document namespaces for the two collections before filtering. The analysis centers the original pool by dataset and uses 20,000 Gaussian multiplier draws with seed 17122026 for the maximum absolute studentized deviation across 12 contrasts. The interval reference uses P minus H. Figure 3 negates this convention. This is a replay of recorded interventions. It does not reconstruct the two original index binaries.

## Service evidence

`requests.npz` contains three arrays. Sort unique (seed, setting, workers, mode, repetition) keys from rounds.csv to index 823 traces. Stage has dimensions 823 × 2,358 × 4. Each repetition includes 358 calibration and 2,000 held-out requests. Columns contain the start relative to the first start in that pool, search duration, expansion duration in nanoseconds and the local lane number. QPS uses the maximum relative completion time. The order within a pool is the permutation generated from the recorded schedule plus the repetition. Restore question order before comparing settings.

Code and ratio use the 58 sorted (seed, setting) keys, with rows in stable question order. Code bits 0–4 record which exact neighbors were returned. Bit 5 marks the first neighbor in the first position and bit 6 marks complete coverage. Ratio contains the five approximate-to-exact distance ratios, sufficient to recompute the inverse mean ratio. The replay validates 1,646 timing records and 350 quality records before checking calibration decisions. The merge limit is recomputed per omitted round. Thresholds share observations. Use the 108 P95 breakpoints for the latency sweep.

`tables/scnet8/summary` includes the one-worker selection lock, sampled clocks and memory summaries. Start, warm and end measurements yield 2,469 group snapshots. Compare group PSS maxima and changes in private dirty pages. Do not add RSS values across forked processes to estimate physical consumption. No additional marginal timing archive is needed.

## Reader evidence

`reader-counts.npz` stores numerical scoring inputs. The last dimension contains the predicted token count, reference token count, multiset overlap, special-answer veto and exact-match score (0 or 100). Exact answers score 100. Otherwise a veto gives zero and a non-vetoed answer scores 200 times the overlap divided by the sum of token counts. For T09 we keep statistics for the reference with maximum F1. 
Response and reference texts are excluded. The holdout.npz arrays are indexed by build, arm and match. The two rows of each pair are HNSW and refined IVF-PQ, with exact-hit counts, first annotated hits, coverage and restored coverage in the last dimension. See aggregate/README.md.

## Additional measurements

The files below are in measurements/. They extend the observation tables in evidence/.

* reference_counts.npz includes numerical tuples for all candidate references (1,732 tuples for 1,716 responses). Each pointer array slices the reference candidates for one completion. The replay chooses the first maximum F1 for each response. Text and individual response digests are excluded.
* paired_paths.npz stores positions in the generated collection for the two main seed-11 paths. A negative value marks padding. These positions support reconstruction of the NeMo disagreement set.
* main, wiki, bge and mini NPZ files record retrieval measurements for historical controls. Document positions refer to regenerated corpora. Row, ptr and ip encode the sequence of inner-product requests, their offsets and values. The replay checks the order of requested document positions and output arrays against targets.json. Those positions and other numeric measurements can be linked back to public material.
* placement.npz, layouts.json and windows.csv support a separate placement diagnostic with 128,000 request timings. counters.json supports the event-counter diagnostic with 64,000 requests. Only the validated CORE event group is used. No additional throughput samples are pooled with the main experiment.

## Additional measurements in 2.1.0

See [checks/FIELDS.md](checks/FIELDS.md) for the hnswlib calibration and paired evaluation outcomes, and for the Hygon and Ryzen clocks. The Hygon subset repeats measurements already in the original service grid. Do not pool them as extra runs.
