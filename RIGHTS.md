# Rights, provenance and reuse

**Yuhang Zhou · Version 2.1.0 · 2026**

This distribution uses two licenses for distinct contributions. They apply only to rights held by the author. Credit Yuhang Zhou, *When Recall@5 Misleads*, version 2.1.0, [source and release](https://github.com/zyhiodjaoisd/rank-specific-ann-public/releases/tag/v2.1.0).

| Material | Terms |
|---|---|
| Original software and scripts, including the cohort generator, statistical checks and service adapter | [MIT](LICENSE). Retain the copyright and permission notices. |
| Original documentation, summary statistics, experimental measurements and their original arrangement, including the numerical records per question, reference and request | [Creative Commons Attribution 4.0 International](https://creativecommons.org/licenses/by/4.0/) to the extent these contributions are subject to rights the author can license. See the [legal code](https://creativecommons.org/licenses/by/4.0/legalcode.en). |
| Third-party works, source databases, models, third-party identifiers and any underlying rights | Excluded from the author's grants. Upstream terms continue to apply. See [source notices](study/SOURCES.md). |

When reusing material under CC BY 4.0, give appropriate credit, retain applicable notices, link to the license and source where reasonably practicable, and identify modifications, including previous modifications. Do not imply endorsement. The license does not restrict facts or uses for which no permission is required. The nested archives preserve the earlier notices, including the bibliographic form ZHOU, Yuhang. Their scope statements describe the earlier distribution. The additional grant above covers the author's new contributions in this version.

## What the numerical records represent

* evidence/ contains measured hits, support-match indicators, coverage, paired outcomes and timings. The group numbers are derived from shared supports. The score tuples are measurements of normalized lengths, overlap, the special-answer rule and exact match.
* measurements/ contains search results in the locally constructed numbering system, scores and margins, ordered inner-product measurements, per-reference scoring counts and hardware observations. Positions and flags may be linked to public material. They are not anonymous. [Field definitions](FIELDS.md) describe the encoding.
* The reconstruction code and experiment checks use aggregate fingerprints. The original source text, raw support lists, question-ID lists, generated replies, token streams, model weights, original indexes and runtime images are outside this distribution. The article is also excluded.

## Inputs obtained separately

* Consult [sources and transformations](study/SOURCES.md) and [input locations and checksums](study/public-inputs.json) for HotpotQA, MuSiQue, SQuAD, English Wikipedia, 2WikiMultihopQA and the conversions. Respect the applicable attribution and share-alike provisions, including any applicable database rights. No upstream dataset is relicensed under the author’s CC BY grant.
* The [IRCoT examples by Trivedi et al.](https://github.com/StonyBrookNLP/ircot/tree/3c1820f698eea5eeddb4fba3c56b64c961e063e4) are used to regenerate pilot exclusions. Obtain that input directly from its provider.
* Obtain software dependencies and BGE, E5, Qwen, Gemma or Mistral NeMo model files from their providers under the applicable terms. See study/rebuild/readers.py and study/tools for the model versions.

Checksums verify integrity. Locally regenerated workspaces can contain third-party text, source IDs, annotations, model outputs and derived representations. Check applicable permissions and attribution obligations separately before redistributing any such material.


The checks directory includes original C++ and Python experiment programs, documentation and numerical observations under the same division of rights. The [hnswlib 0.8.0 dependency](https://pypi.org/project/hnswlib/0.8.0/) is obtained separately. No upstream header, model, raw text, original reader response, service credentials, machine log or index binary is added in this version.
