# Experiment guide

The commands below assume the directories from Step 3 of [README](README.md). Use a shell with the CPU environment active. All scripts that operate on research data should run outside shared public folders. Keep Python optimization disabled. A failed digest is a discrepancy to report, even when summary values happen to match.

| Evidence in the paper | Recorded evidence and calculations | Fresh execution |
|---|---|---|
| Design and evaluation sets | study/STUDY.md and regenerate/cohorts.py | README Step 3 |
| Matched recall, first-neighbor repairs and rank breakdown | aggregate/effects.py, evidence/holdout.npz, study/checks and study/tables | Main run and verify below |
| Historical repairs and controls | paths/legacy.py, paths/project.py, evidence/historical.npz and numeric.py | Step 3 for graph replay, history.py for mixed builds |
| Service frontiers and decisions | evidence/requests.npz, evidence/rounds.csv, numeric.py, service/evidence.py | [Service instructions](service/README.md) |
| Cross-corpus and encoder controls | study/checks, study/tables and study/rebuild/transfer.py | Transfer and historical 2Wiki commands below |
| Reader outcomes | measurements/reference_counts.npz, paths/restore.py and numeric.py | Reader commands below |

## Checks added in 2.1.0

Section 3.4 uses [checks/quality.py](checks/quality.py) and graph.cpp. Section 5.5 and Table 5 use [checks/stage.py](checks/stage.py) and repeat.py with the same service kernels. See the [commands and system requirements](checks/README.md). To replay just these additions, run the following from the artifact root.

~~~sh
python -B checks/replay.py
~~~

## Scope of the historical replay

The input builder sorts source IDs and normalized texts and applies the historical filters, permutations and digest orderings. It reserves 2,600 early training examples. The additional 400 cases exclude prior text and supports. The holdout has 4,000 distinct supports. The original exclusion intake duplicated 100 validation examples. Those examples are included once here through the full validation set. The serialization of the intake differs, with a separate digest. Final rows, labels, split and question tokens retain their original checks.

The generator computes dataset membership from upstream data. It does not read a supplied list of question IDs. The adapter in regenerate/ creates the compatible driver, inputs and reference checks. Use this adapter in place of the historical four-file intake in study/prepare_study.py.

The ranked starts and inner products in measurements/ preserve observed decisions. Step 3 reconstructs the graph, traverses the requested neighbors in order and verifies the 59 resulting arrays. Recreating all original search executions entirely from scratch is a different test. Some historical controls start at measured rankings. No original index binaries are required for this replay.

## Main run

Use a separate GPU environment. Set GPU_PY to the absolute path of its executable. The reference encoder used Python 3.8.0, PyTorch 2.4.1+cu121 and NumPy 1.24.1. Inspect study/tools/encode_transfer.py for transfer dependencies. Allow substantial additional storage for models, embeddings, indexes and evaluation. The commands below can take hours. Keep Step 3 outputs in place. For development use seed 11 and arms P E. For the complete run use all of the following.

~~~sh
D=../generated/main/driver
J=../generated/main/job
R=../raw
python -B "$D/run.py" --raw "$R" --out "$J" --resume --cuda-python "$GPU_PY" --seeds 11 23 37 --arms P C D E --report-dir ../main-report
python -B "$D/verify.py" "$J" --seeds 11 23 37 --arms P C D E --require-identical --report-dir ../strict-report
~~~

Review both reports. Host libraries, floating-point operations and insertion schedules may change serialized indexes or search results. Some checks, including the service input export, require exact bytes. Record drift explicitly. For the original service measurements, the archive includes request times for offline analysis regardless of build drift.

## Transfers and construction controls

Use the same D, J, R and GPU_PY. The fetch step obtains the pinned E5 model. Omit --download if already supplied. Keep transfer separate from the earlier legacy directory, which contains only the Step 3 preparation for 2Wiki.

~~~sh
python -B "$D/transfer.py" fetch --raw "$R" --job "$J" --out ../transfer --download
python -B "$D/transfer.py" prepare --raw "$R" --job "$J" --out ../transfer
python -B "$D/transfer.py" encode --raw "$R" --job "$J" --out ../transfer --cuda-python "$GPU_PY"
python -B "$D/transfer.py" exact --raw "$R" --job "$J" --out ../transfer
python -B "$D/transfer.py" search --raw "$R" --job "$J" --out ../transfer
python -B "$D/transfer.py" score --raw "$R" --job "$J" --out ../transfer
python -B "$D/wiki_legacy.py" --job "$J" --out ../transfer --cuda-python "$GPU_PY"
~~~

For the mixed-precision construction controls the CPU interpreter also needs onnxruntime 1.32.0. The full vectors stage creates the mixed matrix.

~~~sh
python -B "$D/history.py" queries --raw "$R" --job "$J" --out ../history
python -B "$D/history.py" vectors --raw "$R" --job "$J" --out ../history --cuda-python "$GPU_PY"
python -B "$D/history.py" exact --raw "$R" --job "$J" --out ../history
python -B "$D/history.py" build --raw "$R" --job "$J" --out ../history
~~~

## Reader experiments

Step 3 suffices for both prompt checks. The T09 reconstruction uses 42 exclusions, 331 eligible cases and 200 selected cases in four conditions. NeMo uses recorded seed-11 result positions for 58 disagreements. No original generated replies are required.

~~~sh
python -B paths/reader.py --job ../generated/main/job --raw ../raw --out ../readers --study t09
python -B paths/reader.py --job ../generated/main/job --raw ../raw --out ../readers --study nemo
~~~

For new observations add --generate and use a fresh output directory. Run Ollama locally on 127.0.0.1 port 11434 with the required model versions. T09 uses qwen3-vl:2b-instruct-q4_K_M and gemma3:4b. NeMo uses mistral-nemo:12b-instruct-2407-q4_K_M. The code checks model digests in the readers and actual_reader modules. Model availability, access terms and hardware are independent of this archive. Save the new logs locally and compare the generated CSV files and reader.json. New generations can differ. The offline checks verify alias selection, F1 and intervals from counts. They cannot test the normalization of unseen original strings.
