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
Module6_OptionB.ipynb
module6_outputs/                       # Created when the notebook runs
├── decoding.csv                       # Nine generated responses and metrics
├── decoding.png                       # Response length comparison
├── sensitivity.csv                    # Two audience-conditioned responses
├── retrieval.csv                      # Document similarity scores
├── retrieval.png                      # Cosine similarity chart
├── rag.csv                            # Baseline and retrieval-enhanced answers
└── Module6_Technical_Report.pdf        # Run-derived technical write-up
```

## Submission

Submit the executed notebook (or a public repository link with reproduction instructions) and the required 1–2-page PDF write-up. The notebook generates a report using actual run outputs; review it for qualitative interpretation and verify the page count before submission.

## References

- Qwen Team. (2024). [Qwen2.5-0.5B-Instruct model card](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct).
- Yang et al. (2024). [Qwen2 Technical Report](https://arxiv.org/abs/2407.10671).
- Qwen Team. (2024). [Qwen2.5 Technical Report](https://arxiv.org/abs/2412.15115).
- Sentence Transformers. [all-MiniLM-L6-v2 model card](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2).

## Execution status

This README documents the supplied notebook's implementation. Successful execution and experimental results must be confirmed in the target environment; no unverified performance or accuracy results are reported here.

