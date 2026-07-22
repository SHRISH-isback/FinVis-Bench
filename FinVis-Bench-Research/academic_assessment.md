# Academic Assessment: Feasibility, Novelty & Scalability of FinVis-Bench

This document provides a candid, rigorous peer-review style assessment of **FinVis-Bench** and the **C-X-Doc2Chart** framework, identifying what makes it a competitive submission and what critical gaps must be closed before submitting to ARR.

---

## 1. Academic Novelty & Contribution (Why it can get accepted)

The project stands on a strong scientific foundation. Standard benchmarks focus either on text-to-SQL/code generation (HumanEval, MBPP) or single-turn document QA (DocVQA). 

FinVis-Bench introduces a unique intersection: **Multi-Turn Intent-Driven Visual Code Compilation grounded in multi-document sources**.

### The Value Matrix:
* **The Vulnerability (Laban et al., ICLR 2026):** Leveraging the established finding that LLMs lose context and decay over multi-turn interactions. instantiating this in execution-critical python code generation is a very clean experimental setup.
* **The Methodological Contribution (C-X-Doc2Chart):** Introducing a state-aware execution architecture that prevents code degradation and numerical drift using an **Intent Diff Router** and **AVS**. This is a solid, training-free engineering framework that can serve as a strong baseline/wrapper.
* **The Evaluation Pipeline:** Using AST matching for data preservation, sandbox execution for runtime correctness, and LMM-as-a-judge for layout alignment is rigorous and avoids the pitfalls of textual metrics (BLEU/ROUGE).

---

## 2. Scalability Analysis & Bottlenecks (Where it might fail)

To scale this project for an academic submission, you need to address three key scaling challenges:

### 1. Dataset Generation (High Priority)
* **The Issue:** The benchmark currently has only **1 pilot cluster** (`pilot_cluster_001.json`). To be statistically significant for an NLP conference, a benchmark dataset requires at least **100+ document clusters** (consisting of 300 to 500 total evaluation turns).
* **The Fix:** Create a script to semi-automatically generate these clusters. 
  1. Extract table templates from PDF filings.
  2. Use a strong model (e.g. GPT-4o) to generate candidate multi-turn user prompt graphs based on those tables.
  3. Manually inspect and verify a gold-standard subset to ensure the target data tables and required variables match exactly.

### 2. Document Context Ingestion (High Priority)
* **The Issue:** Currently, the evaluation pipeline does not parse or load the PDF documents listed in the cluster metadata. If the model has to guess the financial figures, the benchmark evaluates the model's *prior memorization*, not its *cross-document reasoning capability*.
* **The Fix:** Implement a document parsing layer.
  * Extract tables from the filings as markdown text.
  * Cache them locally in `data/raw_documents/extracted_tables/`.
  * Pass these tables as a `### Data Context` block in the prompt context of Turn 1.

### 3. Evaluation Cost & Rate-Limits (Medium Priority)
* **The Issue:** The Visual LMM Judge relies on Gemini's API. The free tier quota (20 requests per day) will cause execution loops to crash with `429 Resource Exhausted` errors once you scale to 10+ clusters.
* **The Fix:** 
  * Switch to a paid tier (which is still very inexpensive for Flash models).
  * Or integrate a local open-weights vision model (e.g., `Qwen2-VL-7B-Instruct` or `Llama-3.2-Vision`) running via Ollama/vLLM to act as the visual judge completely offline.

---

## 3. Recommended Roadmap for ARR Submission

To prepare the project for the August ARR submission window, we suggest the following 4-phase plan:

```mermaid
graph TD
    A["Phase 1: PDF Table Extraction (Week 1)"] --> B["Phase 2: Dataset Scaling (Week 2)"]
    B --> C["Phase 3: Multi-Model Evaluation (Week 3)"]
    C --> D["Phase 4: Manuscript & Draft (Week 4)"]
```

### Phase 1: PDF Table Extraction
* Install `pdfplumber` or `pypdf` in `requirements.txt`.
* Write a script that iterates over all PDFs in `data/raw_documents/10K/` and extracts the major tabular financial sections, saving them as lightweight markdown files.

### Phase 2: Dataset Scaling
* Expand the dataset from 1 pilot cluster to 100 clusters.
* Ensure a balanced representation of queries:
  - 40% Cross-Doc Aggregations (Turn 1).
  - 30% Structural Mutations (Turn 2).
  - 30% Context/Annotation Injections (Turns 3–4).

### Phase 3: Multi-Model Evaluation
* Run the pipeline across all 6 models defined in `run_pipeline.py`.
* Collect performance metrics:
  - **Pass@1 Rate** (Pillar 1).
  - **AST Preservation Rate** (Pillar 2).
  - **Visual Alignment Score** (Pillar 3).
* Calculate the **Multi-Turn Degradation Rate ($\Delta$)** to demonstrate how your stateful framework prevents the performance drop observed in the stateless baselines.

### Phase 4: Manuscript Writing
* Structure the paper as follows:
  1. **Introduction:** Detail the transition from static text-to-chart to multi-turn cross-document conversational visualization.
  2. **FinVis-Bench Dataset:** Present statistical metrics of your 100-cluster corpus.
  3. **C-X-Doc2Chart System:** Explain the mechanics of the Intent Diff Router and AVS.
  4. **Experiments:** Compare proprietary and open-weights models. Present the degradation rates and how your framework flattens them.
