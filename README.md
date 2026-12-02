# Module 6 – Pre-trained LLM and Retrieval-Augmented Generation

**Author:** Larkin Walker  
**Institution:** Old Dominion University (ODU)  
**Assignment:** Module 6 Technical Assignment – Option B(b)  
**Environment:** Wahab HPC / Open OnDemand JupyterLab

## Overview

This notebook investigates how decoding strategies, prompt wording, and retrieval-augmented generation (RAG) influence the responses of a pre-trained large language model in cybersecurity supply chain risk management (C-SCRM). It uses cybersecurity questions related to third-party dependencies, software bills of materials (SBOMs), vulnerability prioritization, and exploitation evidence.

The workflow performs inference without training or fine-tuning model weights. It supports the broader investigation of evidence-grounded cybersecurity vulnerability explanations.

## Models and configuration

| Parameter | Configuration |
| --- | --- |
| Language model | `Qwen/Qwen3-4B-Instruct-2507` |
| Embedding model | `sentence-transformers/all-MiniLM-L6-v2` |
| Random seed | 42 |
| Maximum generated tokens | 220 per response |
| Retrieval method | Cosine similarity of normalized embeddings |
| Retrieved documents | Top 2 per question |
| Knowledge corpus | 10 authored cybersecurity summaries |
| GPU recommendation | 16 GB GPU memory or more |

## Experiments

### 1. Decoding strategies

Three cybersecurity questions are evaluated using three decoding strategies, producing nine responses.

| Strategy | Configuration |
| --- | --- |
| Greedy | Sampling disabled |
| Temperature | Temperature = 0.8, top-p = 1.0 |
| Nucleus | Temperature = 1.0, top-p = 0.9 |

The notebook records generated text, token counts, inference time, and whether the generation token limit was reached. Bar charts compare response lengths and generation times. Responses should be reviewed for coherence, repetition, variation, and unsupported claims.

### 2. Prompt sensitivity

Two prompts are compared using greedy decoding:

- Explain how to respond to a software vulnerability.
- Explain how to respond to an actively exploited software vulnerability.

The comparison examines whether the additional wording changes the model's treatment of urgency, containment, prioritization, and monitoring.

### 3. Minimal RAG

A fixed corpus of ten cybersecurity summaries covers C-SCRM, SBOMs, CISA KEV, NVD, CVSS, EPSS, dependencies, provenance, remediation, and continuous monitoring.

```mermaid
flowchart TD
    A[Cybersecurity question] --> B[MiniLM query embedding]
    C[Ten cybersecurity documents] --> D[MiniLM document embeddings]
    B --> E[Cosine similarity ranking]
    D --> E
    E --> F[Retrieve top two documents]
    F --> G[Question and retrieved evidence]
    G --> H[Qwen language model]
    A --> I[Qwen baseline without evidence]
    H --> J[Compare responses]
    I --> J
```

Three questions are evaluated with and without retrieved evidence, producing six responses. The notebook exports retrieval rankings, similarity scores, a similarity heatmap, and generated answers. RAG responses are prompted to cite document IDs. Citation relevance and factual support must be checked manually.

## Requirements

- ODU Wahab HPC access and Open OnDemand JupyterLab
- Python 3.10 or later
- PyTorch compatible with the allocated GPU
- GPU allocation recommended; CPU inference may be slow and memory intensive
- Network access to Hugging Face or locally staged model directories
- Python packages: Transformers, Sentence Transformers, Accelerate, pandas, NumPy, Matplotlib, Hugging Face Hub, and IPython

Docker is not required.

## Running on Wahab

1. Open ODU Wahab Open OnDemand and sign in.
2. Start a JupyterLab session with a GPU allocation and sufficient memory.
3. Upload `Module6_Wahab_LLM_RAG.ipynb` to your working directory.
4. Select a Python kernel with compatible PyTorch installed.
5. If dependencies are missing, run the notebook's installation cell:

   ```python
   %pip install "transformers>=4.51,<5" "sentence-transformers>=4,<6" accelerate pandas matplotlib huggingface_hub
   ```

6. Restart the kernel after installation and select **Run All Cells**.
7. Review the generated responses, charts, and retrieval rankings.
8. Complete `module6_results/manual_review.csv` with observations and supporting excerpts, then rerun the final export cell to refresh the ZIP archive.

If model downloads are restricted, stage the models in accessible directories and set the following environment variables before running the model initialization cells:

```python
import os
os.environ['MODULE6_MODEL'] = '/path/to/local/qwen-model'
os.environ['MODULE6_EMBED'] = '/path/to/local/minilm-model'
```

## Generated output files

```text
module6_results/
├── environment.json
├── settings.json
├── decoding.csv
├── decoding_tokens.png
├── decoding_seconds.png
├── prompt_sensitivity.csv
├── corpus.csv
├── retrieval.csv
├── retrieval_heatmap.png
├── rag.csv
└── manual_review.csv

Module6_Results.zip
```

The JSON files record experiment settings and environment information. CSV files contain model responses, retrieval evidence, and manual review fields. The ZIP archive packages the results directory for submission or further analysis.

## Evaluation and limitations

The notebook uses qualitative response evaluation rather than an automated factual accuracy benchmark. Review whether retrieved documents are relevant, whether answers accurately reflect the evidence, and whether cited document IDs support the associated claims.

The corpus is a small, fixed instructional collection of authored summaries, not a live NVD or CISA KEV feed. The experiments do not establish production-level retrieval performance or vulnerability assessment accuracy. Fixed seeds improve repeatability but do not guarantee identical outputs across hardware and software versions.

**Execution status:** The supplied notebook contains no saved execution outputs. Experimental findings must be established by running the notebook and inspecting the results.

## Relevance to the course project

RAG provides external evidence at inference time without modifying model weights. This is relevant to C-SCRM because vulnerability information and exploitation evidence change over time. Prompt engineering alone does not provide updated evidence, while fine-tuning does not guarantee current factual knowledge. Effective RAG depends on retrieval quality and faithful use of the retrieved evidence.

## References

- [Qwen3-4B-Instruct-2507 model card](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507)
- [Qwen3 Technical Report](https://arxiv.org/abs/2505.09388)
- [Vaswani et al. (2017). Attention Is All You Need](https://arxiv.org/abs/1706.03762)
- [Lewis et al. (2020). Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks](https://arxiv.org/abs/2005.11401)
- [MiniLM embedding model card](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2)
- [NIST SP 800-161 Rev. 1, Update 1](https://csrc.nist.gov/pubs/sp/800/161/r1/upd1/final)
- [CISA Software Bill of Materials](https://www.cisa.gov/sbom)
- [CISA Known Exploited Vulnerabilities Catalog](https://www.cisa.gov/known-exploited-vulnerabilities-catalog)
- [NIST National Vulnerability Database](https://nvd.nist.gov/)
- [FIRST CVSS](https://www.first.org/cvss/) and [EPSS](https://www.first.org/epss/)

Additional corpus source URLs are exported in `corpus.csv`.
