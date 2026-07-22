# Comparative Analysis: FinVis-Bench vs. ChartEditBench

This document provides a detailed comparison between **FinVis-Bench** (with the **C-X-Doc2Chart** framework) and **ChartEditBench** (Kapadnis et al., Feb 2026). It highlights the paradigm shifts, methodological advancements, and evaluation differences between the two works to strengthen the academic positioning of FinVis-Bench for conference submission (e.g., ARR/ACL).

---

## 📊 Summary Comparison Matrix

| Feature / Dimension | ChartEditBench (Feb 2026) | FinVis-Bench (Our Work) |
| :--- | :--- | :--- |
| **Primary Domain** | General multi-turn chart editing | Complex financial document visualization |
| **Input Context** | None (Pre-isolated data blocks/scripts) | Unstructured multi-document filings (SEC 10-K/10-Q) |
| **State Evaluation** | Multi-Turn visual editing loops | Stateful multi-turn conversational reasoning & code decay |
| **Core Tasks** | Style adjustment & structural edits on clean arrays | Cross-doc aggregation, scale normalization, and style refactor |
| **Data Extraction** | ❌ (Data is already isolated in the initial script) | ✅ (Requires extraction from dense financial tables) |
| **Framework Contribution**| ❌ (Benchmark/evaluation dataset only) | ✅ (C-X-Doc2Chart stateful wrapper baseline) |
| **Data Integrity Checking**| ❌ (Evaluates visual match of final chart) | ✅ (AST comparison ensures data is not mutated during style shifts) |
| **Key Metric** | Visual goal satisfaction accuracy | Multi-Turn Degradation Rate ($\Delta$) + AST preservation |

---

## 🔍 Deep-Dive Differences

### 1. Document Ingestion & Data Extraction (Grounding)
* **ChartEditBench:** Assumes the data is already cleaned and isolated inside the chart script as arrays or dictionary parameters. The model only edits the visualization code directly from an existing script without external document references.
* **FinVis-Bench:** The visualization task is grounded in **raw, messy, unmined financial documents** (e.g., multi-period SEC filings). The model must parse complex PDF tables, align divergent schemas across multiple competitor companies (e.g., Apple vs. NVIDIA), and normalize units (e.g., millions vs. billions) before a single line of chart code can be written.

### 2. Conversational State & Code Decay Mechanics
* **ChartEditBench:** Tracks sequential edits based on localized visual goals or feedback loops (e.g., "add a legend", "change to horizontal bar chart"). It measures whether the VLM can successfully apply these stylistic adjustments.
* **FinVis-Bench:** Explores a fundamental vulnerability of transformers: **context window decay and rigid early dependencies in multi-turn interactions** (grounded in Laban et al., ICLR 2026). It explicitly evaluates whether cosmetic modifications on Turn 2 (e.g., "make the bars emerald green") cause the model to lose track of the data context from Turn 1, triggering numeric hallucinations, scale errors, or code regression.

### 3. Methodological Framework: C-X-Doc2Chart
* **ChartEditBench:** Primarily a benchmark dataset of 5,000 multi-turn edit chains. It does not propose an architectural solution to prevent code degradation.
* **FinVis-Bench:** Accompanied by **C-X-Doc2Chart**, a stateful framework designed to counter context decay. It introduces:
  * **Active Visualization State (AVS):** Keeps code, data, and style configurations cached in isolated layers.
  * **Intent Diff Router / Interpreter:** Evaluates if a query is purely aesthetic, allowing the engine to **bypass document extraction loops** completely for style changes. This ensures data arrays in the AVS are never exposed to subsequent extraction hallucinations.
  * **Delta Code Generator:** Prevents code regression by performing localized AST/string delta modifications instead of recreating the codebase from scratch.

### 4. Advanced Programmatic Evaluation Strategy
* **ChartEditBench:** Uses Visual MLLMs to evaluate if the visual goals are met in the compiled chart image.
* **FinVis-Bench:** Uses a robust, execution-based 3-pillar gate:
  1. **Programmatic Sandbox Executability:** Running the code in a secure container to check for exit code 0 (Pass@1).
  2. **Abstract Syntax Tree (AST) Data Validation:** Analyzing the code's syntax tree programmatically to verify that aesthetic modifications on Turn 2 did not silently corrupt the target data values from Turn 1.
  3. **Visual Constraint Tracking:** Utilizing an MLLM-as-a-judge for layout alignment and styling adherence.
  4. **Multi-Turn Degradation Rate ($\Delta$):** Quantifying performance drop across dialogue turns ($\Delta = \text{Score}_{\text{Turn 1}} - \text{Score}_{\text{Turn 2}}$).

---

## ✍️ Academic Positioning Strategy (For your paper)

When writing your Related Work and Introduction sections, position FinVis-Bench as the **next logical evolution** of chart generation:

> *"While pipelines like **Doc2Chart** (EMNLP 2025) pioneered intent-driven visual code compilation from text, they remain strictly stateless and single-turn. More recently, **ChartEditBench** (Feb 2026) introduced multi-turn chart editing to evaluate Visual Language Models; however, their evaluation assumes pre-isolated, clean data arrays. **FinVis-Bench** bridges this gap by grounding multi-turn editing directly in complex, multi-document financial filings. By introducing the **C-X-Doc2Chart** state-aware architecture, we demonstrate how isolating the aesthetic layer from the data layer via an Intent Diff Router prevents the numeric degradation and context decay common to standard conversational interfaces."*
