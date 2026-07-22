Here is your finalized, publication-grade research proposal. This version is mathematically rigorous, seamlessly incorporates the landmark findings of **ICLR 2026** and **Fin-RATE (2026)**, and formats your ideas to target the **August ARR submission window**.

---

# Research Proposal

**Project Title:** FinVis-Bench: A Conversational, Cross-Document Evaluation Benchmark and Framework for Intent-Driven Financial Visualization

**Principal Investigator:** Shrish Kiran Kadam

**Advisor:** Dr. Manish Shrivastava

**Affiliation:** Machine Translation and NLP (MTNLP) Lab, International Institute of Information Technology (IIIT), Hyderabad

**Target Venue:** August ARR (ACL Rolling Review) Submission Window

---

## 1. Introduction & Motivation

Document Intelligence has advanced significantly with the emergence of intent-driven visualization systems. Pipelines such as *Doc2Chart* (EMNLP 2025) have demonstrated that Multimodal Large Language Models (MLLMs) can synthesize visual charts directly from unstructured text and tables in a zero-shot manner by decoupling intent decomposition from code generation.

However, real-world corporate analytics workflows deviate sharply from these static, single-shot setups. Financial analysts routinely perform **longitudinal tracking** (monitoring trends across consecutive fiscal quarters or years) and **cross-entity benchmarking** (comparing metrics across multiple competitor portfolios simultaneously). Furthermore, data exploration is inherently **conversational and multi-turn**; analysts iteratively adjust visual styling, filter data slices, or switch chart types over an ongoing dialogue sequence.

Current frontier models and code-generation pipelines collapse in these environments. When navigating multi-page regulatory filings (such as SEC Form 10-K disclosures), models suffer from rapid context-window saturation, scale blindness, and severe multi-turn code decay.

To bridge this critical gap, this project introduces **FinVis-Bench**, a specialized dataset and benchmarking suite to evaluate conversational, multi-document financial visualization, alongside **C-X-Doc2Chart (Conversational Cross-Doc2Chart)**, a state-aware execution architecture designed to preserve data integrity and prevent code regression across complex dialogue timelines.

---

## 2. Theoretical Framework & Literature Grounding

This research acts as a direct engineering solution to the systematic model vulnerabilities exposed in the latest 2026 literature across three foundational vectors:

* **The Multi-Turn Reliability Collapse (ICLR 2026):** The landmark study *“LLMs Get Lost in Multi-Turn Conversation”* (Laban et al., ICLR 2026) revealed that all leading frontier models suffer an average **39% accuracy drop** when transitioning from single-turn to multi-turn tasks. The authors proved that this is a structural failure: models lock onto incorrect assumptions in early turns, causing their operational reliability to collapse by over 112%. **FinVis-Bench** tests this vulnerability in the high-stakes domain of executable financial code generation.
* **Longitudinal & Cross-Entity Weaknesses (Fin-RATE, Feb 2026):** The *Fin-RATE* benchmark demonstrated that shifting LLM evaluation from local, single-document QA to cross-entity tracking over multi-period SEC filings triggers an immediate **14% to 18% degradation in reasoning accuracy**. This drop stems from scale blindness (e.g., misaligning millions versus billions) and schema variations across distinct corporate disclosures.
* **The Baseline Trap (Doc2Chart, EMNLP 2025):** While pioneering text-to-chart automation via intermediate data frames, *Doc2Chart* remains strictly *stateless and single-document dependent*. If a user issues a downstream cosmetic change on Turn 2, the framework must rerun its entire data extraction pipeline from scratch, exposing it to immediate hallucination loops.

---

## 3. Core Contributions

This project delivers a multi-tiered contribution to the natural language processing and document intelligence ecosystems:

1. **The FinVis-Bench Dataset:** A gold-standard, human-verified corpus of **100 multi-document financial clusters** mapping out realistic analyst tracking scenarios with 2-to-3-turn conversational refinement paths.
2. **The C-X-Doc2Chart Architecture:** A training-free framework wrapper introducing stateful memory caches, programmatic unit normalization, and delta code refactoring to visual conversational loops.
3. **An Advanced Programmatic Evaluation Suite:** A bulletproof, multi-layered evaluation framework that rejects passive text-matching metrics in favor of safe execution isolation and structural tree parsing.

---

## 4. Proposed Methodology & Architecture

### Phase 1: The FinVis-Bench Dataset Formulation

The dataset targets authentic corporate regulatory filings (Forms 10-K and 10-Q) from major public technology firms (**Microsoft, Alphabet, Apple, and NVIDIA**) covering the fiscal periods 2023 to 2025.

Each sample in the `.jsonl` corpus contains a structured multi-turn conversation graph:

* **Turn 1 (Cross-Doc Aggregation):** Forces the system to parse multiple dense files simultaneously to synthesize a unified baseline chart (e.g., *"Compare the 2025 R&D expenditures of Apple and NVIDIA in billions of USD"*).
* **Turns 2–3 (Conversational Refinement):** Introduces stylistic or data modifications (e.g., *"Convert this to a horizontal layout and change the color palette to emerald green"*), testing the model's capacity to maintain context without breaking previous rules.

### Phase 2: The C-X-Doc2Chart System Pipeline

To mitigate the stateless vulnerabilities of standard LLM wrappers, the proposed **C-X-Doc2Chart** architecture introduces three stateful components:

```
                  ┌─────────────────────────────────┐
                  │    User Input Query (Turn N)    │
                  └────────────────┬────────────────┘
                                   │
                                   ▼
                  ┌─────────────────────────────────┐
                  │     Intent Diff Interpreter     │
                  └──────┬───────────────────┬──────┘
                         │                   │
               (Aesthetic Edit)       (Data Modification)
                         │                   │
                         ▼                   ▼
         ┌────────────────────────┐ ┌─────────────────────────────────┐
         │ Bypass Extraction Loop │ │   Cross-Doc Mapping Agent       │
         │ Maintain AVS Data      │ │   & Unit Normalizer             │
         └───────────────┬────────┘ └────────────────┬────────────────┘
                         │                           │
                         └──────────► ◄──────────────┘
                                      │
                                      ▼
                  ┌─────────────────────────────────┐
                  │     Delta Code Generator        │
                  └─────────────────────────────────┘

```

* **Active Visualization State (AVS):** A persistent memory token cache tracking the structural data arrays (**Data Layer**), active visual configurations (**Aesthetic Layer**), and the previous turn's executable script (**Code Layer**).
* **Intent Diff Interpreter:** An LLM-driven routing classifier that segments style-only requests from data modifications. If a query is purely stylistic, the architecture explicitly **bypasses document parsing**. This preserves the exact numerical arrays inside the AVS, eliminating subsequent extraction hallucinations.
* **Cross-Doc Mapping Agent & Unit Normalizer:** Intercepts raw data points, harmonizes divergent row labels, and normalizes disparate scales (converting millions to billions programmatically) before rendering.
* **Delta Code Generator:** Instead of rewriting the script from a blank template on Turn 2, this module updates localized code blocks within the active AVS string, preventing multi-turn code decay.

---

## 5. Automated Evaluation Strategy

FinVis-Bench rejects traditional textual metrics (like BLEU or ROUGE) because completely different syntax strings can produce identical visual charts. Instead, the evaluation engine implements three strict programmatic gates:

### Pillar 1: Programmatic Sandbox Executability

The model-generated code block is isolated and executed inside a secure, containerized environment using a background python subprocess.

$$\text{Pass@1} = \mathbb{1}(\text{Process Exit Code} == 0)$$

Scripts that trigger a syntax error, a missing library exception, or an array shape mismatch fail this gate instantly, carrying a score of 0.

### Pillar 2: Abstract Syntax Tree (AST) Data Validation

To ensure that cosmetic shifts do not cause models to silently drop or alter financial parameters, the engine uses Python's built-in `ast` library to analyze the script's code anatomy without executing it. It maps the data tree nodes to verify that the embedded constants match the gold-standard numerical arrays exactly.

### Pillar 3: Visual Constraint Tracking (MLLM-as-a-Judge)

The rendered sandbox artifact (`chart.png`) is passed to an evaluation-focused vision-language model along with the conversation log. The model checks performance against a binary checklist tracking specific conversational instructions (e.g., proper orientation, accurate axis scaling, and color choices).

### Main Performance Metric: The Multi-Turn Degradation Rate ($\Delta$)

The definitive metric for our manuscript will be the performance decay across conversation turns:

$$\Delta = \text{Score}_{\text{Turn 1}} - \text{Score}_{\text{Turn 2}}$$

This metric will mathematically illustrate how severely standard stateless systems decay over a dialogue sequence compared to the stabilized performance of our state-managed architecture.

---

## 6. Experimental Execution & Baselines

The framework will be benchmarked using the highest tiers of current 2026 model intelligence across two major testing modes:

1. **Proprietary Frontiers:** OpenAI GPT-5.5 (Thinking Mode), Anthropic Claude 4.8, and Google Gemini 3.1 Pro.
2. **Open-Weights MoE Models:** Meta Llama 4 Scout (10M Window), DeepSeek V4 Pro, and Alibaba Qwen 3.7 Max.

### Experimental Configurations

* **Long-Context Execution:** Ingesting full 150+ page corporate filings directly into models with expanded token thresholds to analyze raw reasoning density.
* **Retrieval-Augmented Generation (RAG):** Pre-parsing disclosures into extracted markdown tables to evaluate code generation with constrained text inputs.