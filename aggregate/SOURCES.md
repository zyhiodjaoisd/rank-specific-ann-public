# Source acquisition and credit

The [ten-file inventory](public-inputs.json) specifies the local names, upstream locations and digests. These files are retrieved separately by the researcher. The automated fetcher checks the nine pinned repository files and extracts the answerable development member from the authors' MuSiQue ZIP. In the acquisition test the ten final inputs totaled 1,425,244,875 bytes. Temporary downloads can be larger. If automation fails, use the upstream projects and verify local files using `get_inputs.py`. A checksum verifies identity, independently of reuse rights.

| Project and upstream statement | Application |
|---|---|
| [Yang et al., HotpotQA](https://hotpotqa.github.io/) · CC BY-SA 4.0 | Distractor validation and initial training shard. Join context sentences and collect titles. |
| [Trivedi et al., MuSiQue](https://github.com/StonyBrookNLP/musique) · CC BY 4.0 | Answerable v1 development contexts from the authors' archive. |
| [Rajpurkar et al., SQuAD](https://rajpurkar.github.io/SQuAD-explorer/) · CC BY-SA 4.0 | Training paragraphs, normalized and deduplicated. |
| [English Wikipedia contributors, 20231101.en](https://huggingface.co/datasets/wikimedia/wikipedia) · card lists CC BY-SA 3.0 | Paragraphs from the first training shard. The final main collection has 100,000 initial passages, 268,270 further HotpotQA contexts and 631,730 further Wikipedia passages. |
| [Ho et al., 2WikiMultihopQA](https://github.com/Alab-NII/2wikimultihop) and [Parquet conversion](https://huggingface.co/datasets/framolfese/2WikiMultihopQA) · Apache 2.0 project and card labels | Read validation before training shard zero. Remove main-collection matches, deduplicate and collect titles. Review the underlying text separately. |
| [BGE-small-en-v1.5](https://huggingface.co/BAAI/bge-small-en-v1.5) and [E5-base-v2](https://huggingface.co/intfloat/e5-base-v2) · cards list MIT | BGE tokenizer and ONNX checkpoint, E5 checkpoint for transfer provenance. Weights and outputs are local. |
| [Faiss](https://github.com/facebookresearch/faiss) and [the CPU requirements](rebuild/requirements.txt) | Install separately under each distribution's terms. |

The research scripts also reference [Mistral NeMo](https://huggingface.co/mistralai/Mistral-Nemo-Instruct-2407), [Qwen3-VL](https://huggingface.co/Qwen/Qwen3-VL-2B-Instruct) and [Gemma](https://huggingface.co/google/gemma-3-4b-it). The ten inputs cover document reconstruction and encoder provenance. Reader weights, conversions, inference software and generated answers are excluded. Check any required access terms for the actual version in use.

These statements identify the upstream notices consulted during preparation. The project author grants rights only to the original contributions identified in [LICENSE](LICENSE) and [LICENSE-DATA.md](LICENSE-DATA.md). Before redistributing upstream content or derived materials, review the underlying articles, applicable attribution, change notices, share-alike provisions and other conditions. The local reconstruction outputs do not provide a comprehensive article-level attribution register. Keep them outside this release.
