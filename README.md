# When Recall@5 Misleads

**Rank-Specific ANN Errors and Evidence Coverage in Multi-Hop Retrieval**  
Yuhang Zhou · University of Electronic Science and Technology of China · [ORCID](https://orcid.org/0009-0009-0899-8614)

**Release 2.1.0** · [MIT for original code and CC BY 4.0 for original measurements and documentation](RIGHTS.md). Third-party rights are excluded.

[Version DOI 10.5281/zenodo.25458799](https://doi.org/10.5281/zenodo.25458799) · [GitHub release](https://github.com/zyhiodjaoisd/rank-specific-ann-public/releases/tag/v2.1.0)

**New in 2.1.0.** The [implementation and host checks](checks/README.md) add hnswlib 0.8.0 on three paired builds and fixed Faiss comparisons on a second physical host. Run [the offline audit](#2-replay-the-observations-offline) for both the original results and these additions. For the original package see [2.0.0](https://doi.org/10.5281/zenodo.25446775).

Start here. This archive combines the original software and summaries with the cohort generator, numerical observations and replay tools. It needs no author account, access request, reviewer key, supplementary attachment or private repository. The supplied commands run locally. The nested study and aggregate directories preserve [the earlier release](https://doi.org/10.5281/zenodo.25422974) byte for byte. References there to a separate selection or evidence package describe that earlier release. Follow the top-level instructions for this version.

| Goal | Start here | What is needed |
|---|---|---|
| Check the archive | Step 1 | Python 3.11 or newer |
| Recompute experimental statistics | Step 2 | CPU and NumPy |
| Regenerate the cohorts, graph, historical paths and reader prompts | Step 3 | CPU environment, ten data files and one public pilot |
| Construct ANN indexes, evaluate transfers, take new timings or generate new answers | [Experiment guide](GUIDE.md) | Additional software, models and appropriate hardware per experiment |

## 1. Extract once and check integrity

Use artifact.zip from the release assets or the Zenodo record. A Git working copy has extra metadata and will fail the strict file inventory. Use a clean, short path. Work inside the extracted artifact directory. Keep downloads, Python environments and generated files in sibling directories. Check the ZIP digest against the distribution record before running any code. The internal manifest checks every other shipped file and rejects missing, additional, linked or changed files.

~~~sh
python -I -B -S audit.py --inventory
~~~

## 2. Replay the observations offline

These examples use a POSIX shell. In Windows PowerShell activate the environment with ..\env\Scripts\Activate.ps1. Use 64-bit Python. Install dependencies once from PyPI or a local wheel directory. The following pip command requires network access unless wheels are cached.

~~~sh
python -m venv ../env
. ../env/bin/activate
python -m pip install --only-binary=:all: numpy==2.4.6
python -B audit.py
~~~

Expect a final PASS for offline numerical replay. This path checks the recorded observations and the paper's statistical calculations, including paired comparisons, historical repairs, budget choices, performance traces and reader scoring. It does not run a model or recreate timings. See [field definitions](FIELDS.md) and [experiment guide](GUIDE.md).

## 3. Restore the study from upstream inputs

The CPU build uses the four versions pinned below. The Windows reference environment used CPython 3.14.5. Allow several GB for downloads, the working collection and temporary files. Use fresh output paths. Check [source notices](study/SOURCES.md) and [scope of rights](RIGHTS.md) first.

~~~sh
python -m pip install --only-binary=:all: -r study/rebuild/requirements.txt
python -m pip check
python -B study/get_inputs.py ../raw --fetch
python -B audit.py --restore ../raw ../generated --fetch-pilot
~~~

For offline use, copy the ten files listed in [the inventory](study/public-inputs.json) to ../raw, omit --fetch, and replace --fetch-pilot with --pilot ../pilot.txt. Use the [IRCoT pilot file](https://github.com/StonyBrookNLP/ircot/blob/3c1820f698eea5eeddb4fba3c56b64c961e063e4/prompts/hotpotqa/gold_with_3_distractors_context_direct_qa_codex.txt) in raw form with LF line endings and SHA-256 54063a91a5b98687532ff034edf558a180ba3a11eee8394cc516957c243157f3. A changed input fails verification.

Expect 1,000,000 main passages, 3,558 questions (358 calibration, 800 original, 400 additional and 2,000 held out), 3,200 historical observations including 2,000 2Wiki cases, 11,200 ranking lists, and 800 intervention and 116 NeMo prompts. The historical replay uses the supplied search observations with freshly derived graph and gold labels. Recheck the same work directory with the following command.

~~~sh
python -B audit.py --paths ../raw ../generated
~~~

The cohort rules and measured values can be linked to public data. Treat the generated workspace as local research data. Do not include it in a copy of this distribution. No underlying passages, questions, answer strings, model weights or original model replies are provided. The score audit starts from numerical measurements. Testing the original normalization of each generated response would require those replies. The guide describes how to run new inference.
