# Recompute paired uncertainty from aggregate counts

This supplement accompanies the release of *When Recall@5 Misleads* by ZHOU, Yuhang. Use the matching source snapshot at revision `87717ccd3f0e3f6f3b727b725e8ded6563a5a5c3`. Extract this supplement separately, outside that checkout. Run the following from the supplement directory with CPython 3.11+ and NumPy (tested with 2.4.6). Substitute the path to the source root.

~~~sh
python -I -B -S ../study/verify_release.py
python -B effects.py ../study
~~~

## Contents and interpretation

Each of 2,632 rows in counts.csv is a bin with a frequency. The key comprises the construction arm, matching basis, metric, group and integer effect. Each group accounts for 2,000 questions. We include empty bins. There are no identifiers, texts, hashes of individual examples, original question order or lists of which questions occupy a bin.

* A–E comparisons use HNSW minus refined IVF-PQ. The construction ladder uses the later HNSW build minus the earlier one at efSearch 256. Group 11, 23 or 37 denotes a build. The paired_sum group adds the three effects for each question before counting frequencies. This keeps dependence across builds for a single contrast.
* For Recall@5 the effect counts a difference in hits from −5 to 5 per build. For annotated first-neighbor retention, complete coverage and coverage after first-neighbor repair, the per-build effect is −1, 0 or 1. Convert to percentage points by multiplying the mean by 20 or 100 respectively. Divide the paired-sum mean by three.
* The program checks all 128 summary cells including missing comparisons. For the 84 with three builds it recomputes the between-build Student intervals and a marginal bootstrap distribution for each contrast. It also reproduces 1,160 budget intervals using the existing win, loss and tie counts.
* The marginal calculation convolves the empirical distribution 2,000 times by FFT with zero padding to contain the full support. It uses discrete inverse-CDF quantiles. The original calculation used 10,000 shared draws and interpolated sample percentiles. Small differences from that simulation are expected. Separate histograms do not preserve dependence between different contrasts. They cannot reproduce the original random sequence or a simultaneous band. The optional ordered check needs separate controlled data.

For arm E in the high band, the coverage difference is −1.4 percentage points. The marginal percentile interval is [−2.000000, −0.816667]. The recorded Monte Carlo interval is [−2.016667, −0.816667]. The stored study results remain unchanged. These intervals condition on the three builds.

The original program is licensed under [MIT](LICENSE). The author's original counts and explanation are under [CC BY 4.0](LICENSE-DATA.md). The upstream notices in [SOURCES.md](SOURCES.md) also apply. Please cite [the author and study](CITATION.cff).
