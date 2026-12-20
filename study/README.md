# When Recall@5 Misleads

**Rank-Specific ANN Errors and Evidence Coverage in Multi-Hop Retrieval**  
ZHOU, Yuhang · University of Electronic Science and Technology of China · [ORCID](https://orcid.org/0009-0009-0899-8614)

This release contains the study code, 46 aggregate tables and a public reconstruction path for the document collection and main indexes. It supports independent checks of reported counts, corpus construction, encoding and index serialization. Exact evaluation on the historical question selection has a separate access dependency.

## Check the main result offline

Start in a clean checkout or the extracted directory. Use CPython 3.11 or newer. Keep every generated file, environment and download outside this directory. The check reads the full file manifest and rejects extra files, including interpreter caches.

~~~sh
python -I -B -S verify_release.py
~~~

The command runs `reproduce.py quick` and independently compares six working points from [the operating grid](tables/operating_points.csv) with [the paired summary](checks/pairs.csv). It checks the rank decomposition, the first-neighbor repair, 540 budget choices, four placement rounds and the reader comparison conditional on 58 disagreements.

| Method | Exact top-five hits | Complete evidence | Exclusive coverage |
|---|---:|---:|---:|
| HNSW, M 32, efConstruction 200, efSearch 256 | 29,479 / 30,000 | 4,402 / 6,000 | 54 |
| Refined IVF-PQ, 128 probes, 400 candidates | 29,400 / 30,000 | 4,486 / 6,000 | 138 |

Each build uses the same 2,000 HotpotQA questions. Seeds 11, 23 and 37 give three observations per question. The 79 extra nearest-neighbor hits coincide with 84 fewer cases of complete evidence. The difference by exact rank is −92, +9, +60, +39 and +63. Restoring the first neighbor reduces the net deficit from 84 to 25. Calibration matched operating points approximately. These counts alone do not identify the cause of an error or establish a latency ordering.

## Obtain and rebuild the public inputs

See [sources and scope](SOURCES.md) before downloading. Run the CPU steps in a separate environment. The tested Windows x86-64 driver used CPython 3.14.5. Allow at least 12 GiB of free scratch space for one run, plus environments and extra index exports. The reference computer had 32 GiB RAM. Use a filesystem supporting hard links. Install compatible wheels from trusted sources.

~~~sh
python -m pip install -r rebuild/requirements.txt
python -B get_inputs.py ../raw --fetch --report ../download.json
python -B get_inputs.py ../raw
python -B build_public.py ../raw ../job
python -B build_public.py ../raw ../job --check-only
~~~

Only the acquisition command with `--fetch` requests the ten upstream objects. The [inventory](public-inputs.json) binds paths to SHA-256. Nine direct links pin revisions. MuSiQue uses the project archive and verifies the extracted dev file. Omit `--fetch` to use local copies. A retry keeps verified inputs. Use a new report filename. If a provider changes the data, obtain the recorded version and keep the original checksums. Optional `--resume` reuses completed stages in an existing public job. A clean restart uses a new directory.

Expected outputs include 1,000,000 ordered passages, 100 token blocks of 10,000 rows, a CSR title graph with 56,225,725 directed edges, and 100,000 additional 2Wiki passages and their title sets. The latter exclude texts already in the main collection. The E5 checkpoint is verified for provenance. This path builds the main BGE collection.

## Encode and build a main index

Use a second, isolated environment for the next three commands. The historical encoder used CPython 3.8.0, NumPy 1.24.1, PyTorch 2.4.1+cu121 and a GeForce RTX 4050 Laptop GPU. The first command exports the pinned BGE tensors. The second computes one block as an early compatibility test. The third encodes all documents, checking each block and the complete FP32 matrix. Numerical or serialization differences can stop a run. Use a fresh job for a changed stack.

~~~sh
python -B rebuild/weights.py ../raw ../job
python -B check_encoder.py ../job
python -B rebuild/encode.py ../job documents
~~~

Return to the CPU environment. Run one build per process. Seeds are 11, 23 or 37. Arms C, D and E use HNSW with (M, efConstruction) of (16, 40), (16, 200) and (32, 200). Arm P uses IVF-PQ with 1,024 coarse lists and 48 eight-bit subquantizers. Refinement uses the original FP32 matrix at search time.

~~~sh
python -B build_index.py ../job 11 P
python -B build_index.py ../job 11 C
~~~

The scripts reload each index with 64 document probes. These are serialization tests. Repeated calls reuse verified receipts. HNSW stores a compact prefix plus the permutation and shared matrix. Append `--export ../job/standalone.index` to write a new full index. HNSW results use insertion order, so map nonnegative internal IDs through the corresponding seed order array. Thread scheduling and hardware can change graph bytes. The program reports agreement with the recorded fingerprint separately.

## Scope and access

- [checks](checks/) and [tables](tables/) contain aggregate results. The manifests cover file contents. Reported intervals and service summaries are supplied statistics. Re-estimating uncertainty needs paired observations. Measuring throughput needs a controlled machine.
- [Study replay](STUDY.md) describes an optional, separately authorized main-study workflow. Its design supplement is excluded from this release. The public path does not reconstruct historical query assignments, all benchmark runs, reader generations or service traces.
- The other programs in `rebuild/`, `upstream/`, `recorded/`, `checks/`, `tests/` and `tools/` preserve research methods for inspection. Some depend on excluded inputs and site-specific settings. The documented commands above define the standalone public checks. Historical actions such as `reproduce.py full` need additional material.
- See [MIT](LICENSE) and [the software inventory](CODE.sha256) for original code, [CC BY 4.0](LICENSE-DATA.md) for original aggregate results and explanations, and [source notes](SOURCES.md) for third-party material. Cite using [CITATION.cff](CITATION.cff). OpenAI Codex assisted with design, implementation, analysis, figures, drafting and revision.
