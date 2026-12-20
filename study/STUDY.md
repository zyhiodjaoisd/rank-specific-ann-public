# Main study replay with separate authorization

The documented public checks in [README.md](README.md) require no supplement. The exact main-study question selection depends on former development membership and exclusion decisions. Text normalization and hashing do not remove the ability to link those decisions to known records. The files remain outside the public package and outside its license grants. No public download or automatic access is promised.

Only a holder with separate authorization and the matching design ZIP can run this additional path. The ZIP contains four JSON files at the root. They specify development order, exclusions, reference checksums and aggregate comparison targets. The [preparation tool](prepare_study.py) checks the file list and whole-file digests, then creates a private copy of the driver. Keep it on a private volume outside the checkout, outside shared folders and separate from the public output directory.

Use the CPU environment and the public raw inputs. Replace the supplement path with the authorized local file. The private workspace must be new.

~~~sh
python -B prepare_study.py ../restricted-design.zip ../raw ../private
~~~

Expected CPU preparation includes 1,558 development questions, 2,000 holdout questions, tokenized inputs, evidence labels, 1,000,000 passages and the directed title graph. Store all outputs privately. This step computes the selection again and verifies it against the original protocol.

For full main-study computation, use the CPU interpreter to launch the following command with the isolated CUDA interpreter path. Allow additional workspace and time. The driver checks its own intermediate hashes. Inspect the resulting comparison and any graph differences.

~~~sh
python -B ../private/driver/run.py --raw ../raw --out ../private/job --resume --cuda-python /path/to/cuda/python --seeds 11 23 37 --arms P C D E
~~~

The supplement enables the main study only. Historical transfer selections, per-query evaluations, reader traces, runtime images and service measurements have separate dependencies. This document grants no additional permissions.
