
# Module 6 — Pre-trained LLM Workflow (Option B)

ODU Generative AI | Weekly Technical Assignment

## Overview

This standalone assignment explores pre-trained language model inference, decoding strategies, prompt sensitivity, and retrieval-augmented generation (RAG) using general science and astronomy examples. It uses a decoder-only transformer without training or fine-tuning model weights.

## Models and environment

- Language model: `Qwen/Qwen2.5-0.5B-Instruct`
- Embedding model: `sentence-transformers/all-MiniLM-L6-v2`
- Framework: PyTorch and Hugging Face Transformers
- Execution: CPU, FP32 precision; no GPU, CUDA Toolkit, or NVIDIA driver installation required
- Recommended platform: ODU Wahab Open OnDemand JupyterLab
- Recommended allocation: 4 CPU cores, 8–16 GB RAM, 2-hour wall time
- Random seed: 42; maximum 100 new tokens per generation

## Reproducing the experiment

1. Launch a CPU-only JupyterLab session on Wahab (or use a local Python/Jupyter environment).
2. Upload or clone `Module6_OptionB.ipynb` and open it.
3. Run the first cell to install dependencies:

   ```python
   %pip install "torch>=2.6" "transformers==4.57.6" "sentence-transformers>=3.3,<6" pandas matplotlib reportlab
   ```

4. If packages were installed or updated, restart the kernel. Run the remaining cells in order. The first model load requires access to Hugging Face Hub or an existing local model cache.
5. Review all nine decoding outputs, both prompt sensitivity outputs, the retrieved documents, and both RAG answers.
6. Review the generated PDF and add or refine qualitative observations based on the actual outputs. Save the notebook with all cells executed and figures rendered.

The notebook disables TensorFlow and Flax backends and explicitly runs inference on the CPU. Package versions other than Transformers are not fully pinned, so exact results may vary across environments.

## Experiments

### 1. Decoding strategies

Three prompts cover lunar phases, black holes, and the red appearance of Mars. Each is evaluated using three decoding strategies, producing nine responses.

| Strategy | Sampling | Temperature | Top-p | Top-k |
|---|---|---|---|---|
| Greedy | No | N/A | N/A | N/A |
| Temperature | Yes | 0.7 | 1.0 | 0 |
| Nucleus | Yes | 1.0 | 0.9 | 0 |

The notebook records generated text, token counts, and inference time. Compare coherence, repetition, diversity, and factual correctness; response length alone is not a quality measure.

### 2. Prompt sensitivity

Two prompts ask the model to explain gravity in three sentences, changing only the intended audience: a five-year-old versus a physics graduate student. Greedy decoding controls sampling variability. Compare vocabulary, technical detail, and explanation style.

### 3. Retrieval-augmented generation

Eight fictional astronomy exhibit notes form a small knowledge base. MiniLM generates normalized document and query embeddings. Cosine similarity ranks the documents, and the two highest-scoring notes are prepended to the question. The same question is answered with and without retrieved context using greedy decoding.

The query asks for the fictional Aurora observatory's calibration lamp name and calibration cycle duration. The target facts are `Lumen-7` and `47 minutes`. The notebook checks for these strings in each answer. These checks are limited grounding diagnostics, not comprehensive accuracy scores. The exhibit notes are fictional and are not claims about real observatories or missions.

### 4. Adaptation strategy reflection

The notebook compares prompting, RAG, LoRA, and full fine-tuning. RAG is the selected approach for a factual astronomy assistant because external information can be updated without changing model weights. The experiment illustrates autoregressive generation, causal self-attention, decoding, prompt conditioning, semantic retrieval, and grounding.

## Repository structure and generated outputs

```text
README.md
Module6_OptionB.ipynb                 # Executed notebook
module6_outputs/                       # Created when the notebook runs
├── decoding.csv                       # Nine generated responses and metrics
├── decoding.png                       # Response length comparison
├── sensitivity.csv                    # Two audience-conditioned responses
├── retrieval.csv                      # Document similarity scores
├── retrieval.png                      # Cosine similarity chart
├── rag.csv                            # Baseline and retrieval-enhanced answers
└── Module6_Technical_Report.pdf        # Run-derived technical write-up
```

## Experimental results

### Decoding results

| Prompt | Greedy tokens | Temperature tokens | Nucleus tokens |
|---|---:|---:|---:|
| Lunar phases | 100 | 83 | 100 |
| Black holes | 82 | 78 | 52 |
| Mars | 96 | 100 | 100 |
| Mean | 92.7 | 87.0 | 84.0 |

Mean inference times were 20.96, 20.26, and 21.38 seconds for greedy, temperature, and nucleus decoding, respectively. Four responses reached the 100-token limit. The model produced fluent but sometimes incorrect explanations, including misconceptions about lunar phases. Sampling changed response length and wording but did not consistently improve factual accuracy.

### Prompt sensitivity results

The five-year-old gravity explanation used a falling-ball example (60 tokens). The graduate-student explanation introduced mass and distance (78 tokens), but remained relatively basic and exceeded the requested three sentences. This illustrates instruction conditioning and imperfect instruction following without weight updates.

### RAG results

| Rank | Document | Cosine similarity |
|---|---|---:|
| 1 | D2 — Calibration duration | 0.7692 |
| 2 | D1 — Calibration lamp | 0.7379 |
| 3 | D7 — Solar exhibit (distractor) | 0.3241 |

| Target fact | Without retrieval | With retrieval |
|---|---|---|
| Lamp name | Calibration Lamp | Lumen-7 |
| Cycle duration | 10 days | 47 minutes |
| Target facts matched | 0/2 | 2/2 |

Both relevant documents ranked above all six distractors. Retrieval improved target fact matching from 0% to 100% on this single fictional query. This is not a general accuracy benchmark. The experiment demonstrates grounding with external evidence; attention weights were not directly measured.

## References

- Qwen Team. (2024). [Qwen2.5-0.5B-Instruct model card](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct).
- Yang et al. (2024). [Qwen2 Technical Report](https://arxiv.org/abs/2407.10671).
- Qwen Team. (2024). [Qwen2.5 Technical Report](https://arxiv.org/abs/2412.15115).
- Sentence Transformers. [all-MiniLM-L6-v2 model card](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2).

## Execution status

The submitted notebook `Module6_OptionB.ipynb` contains seven executed code cells with sequential execution counts (1–7) and no recorded execution errors. The exported CSV files contain all nine decoding responses, both prompt sensitivity responses, eight retrieval scores, and both RAG responses. Results were checked against the exported data and saved notebook; the model was not independently rerun. Timing and sampled outputs may vary across environments.

