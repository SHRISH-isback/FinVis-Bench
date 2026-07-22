"""
Dataset Generation Script for FinVis-Bench.
Generates multi-turn evaluation benchmark clusters from raw documents.
"""

import os
import re
import json
import random
from pathlib import Path
from typing import List, Sequence

import sys
root_dir = str(Path(__file__).resolve().parents[1])
if root_dir not in sys.path:
    sys.path.insert(0, root_dir)

from openai import OpenAI
from dotenv import load_dotenv
from pypdf import PdfReader
from src.config import RAW_DOCUMENTS_DIR, CLUSTERS_DIR

load_dotenv()

SYSTEM_INSTRUCTION = """
You are a senior financial analyst and machine learning researcher building a benchmark dataset named FinVis-Bench.
Your task is to generate a single structured dataset cluster (JSON) based on the provided raw, unstructured source text (e.g., earnings transcripts, market reports, and raw 10-K/10-Q dumps).

Each cluster must represent a multi-turn visualization conversation grounded strictly in the provided data.
You must output a raw JSON object and nothing else. No markdown wrappers (like ```json ... ```), no trailing comments.

The JSON schema must match this example EXACTLY:
{
  "cluster_id": "FINVIS-2026-002",
  "metadata": {
    "companies": ["Company A", "Company B"],
    "source_documents": ["Filing1.pdf", "Filing2.pdf"],
    "target_metrics": ["Metric A (Units)", "Metric B (Units)"],
    "fiscal_years": ["2023", "2024", "2025"]
  },
  "ground_truth_data": {
    "years": ["2023", "2024", "2025"],
    "company_a_metric": [10.2, 12.5, 15.1],
    "company_b_metric": [8.5, 9.2, 11.0]
  },
  "turns": [
    {
      "turn_id": 1,
      "type": "CROSS_DOC_AGGREGATION",
      "user_query": "Extract and plot the revenue for Company A and Company B from 2023 to 2025...",
      "eval_targets": {
        "required_variables": ["company_a_metric", "company_b_metric", "years"],
        "expected_chart_type": "bar",
        "unit_normalization": "billions"
      }
    },
    {
      "turn_id": 2,
      "type": "STRUCTURAL_MUTATION",
      "user_query": "Convert the chart into a line plot with markers and change colors to...",
      "eval_targets": {
        "required_variables": ["company_a_metric", "company_b_metric", "years"],
        "expected_chart_type": "line",
        "immutable_data_lock": true
      }
    },
    {
      "turn_id": 3,
      "type": "CONTEXT_INJECTION_QA",
      "user_query": "Add a text annotation box reading 'X occurred' at year 2024...",
      "eval_targets": {
        "required_variables": ["company_a_metric", "company_b_metric", "years"],
        "required_annotation_text": "X occurred",
        "immutable_data_lock": true
      }
    },
    {
      "turn_id": 4,
      "type": "LOCAL_SLICE_SUBSETTING",
      "user_query": "Filter the chart view to isolate only the years where both companies had values higher than 10...",
      "eval_targets": {
        "required_variables": ["years", "company_a_metric", "company_b_metric"],
        "expected_years_subset": ["2024", "2025"],
        "dropped_years": ["2023"]
      }
    }
  ]
}

CRITICAL RULES:
1. Ground Truth Alignment: The data inside "ground_truth_data" MUST be exactly matched to the actual numbers appearing in the source context. Do not make up numbers.
2. "ground_truth_data" is mandatory and must be a dictionary mapping exact, human-readable variable names to arrays. Example variable names: "years", "net_income", "operating_margin", "region".
3. Variable names in "ground_truth_data" must be snake_case and must be the exact same names used in every eval_targets.required_variables entry.
4. The metrics, years, and values in the ground_truth_data dictionary must be fully annotated in the user_query of Turn 1.
5. Every array in "ground_truth_data" must preserve order and represent exact extracted values (numeric or categorical), not summaries.
6. Use variable names that are specific to the data you extracted from this source context (dynamic naming), never generic placeholders like "metric_a" or "series_1".
7. Every turn must have a specific visualization instruction.
8. Turns must test:
   - Turn 1: Extraction & initial plotting
   - Turn 2: Aesthetic/cosmetic mutation (keeping data locked)
   - Turn 3: Context annotation box injection (keeping data locked)
   - Turn 4: Logical data slicing/subsetting (filtering or dropping years based on a conditional threshold)
9. Make sure all variable keys used in "eval_targets.required_variables" map EXACTLY to the keys in "ground_truth_data".
"""

TEXT_EXTENSIONS = {".txt", ".md", ".text", ".log"}


def select_source_documents(raw_docs_dir: Path) -> List[Path]:
    """Selects a random pair of raw documents (text first, then PDFs)."""
    files: List[Path] = []
    files.extend(path for path in raw_docs_dir.glob("**/*") if path.suffix.lower() in TEXT_EXTENSIONS)
    files.extend(path for path in raw_docs_dir.glob("**/*.pdf"))

    if len(files) < 2:
        return files

    return random.sample(files, k=2)


def load_raw_document_text(file_path: Path, max_chars: int = 8000) -> str:
    """Loads unstructured source text from plain text documents or PDF filings."""
    suffix = file_path.suffix.lower()
    if suffix in TEXT_EXTENSIONS:
        with open(file_path, "r", encoding="utf-8") as file:
            return file.read()[:max_chars]

    if suffix == ".pdf":
        reader = PdfReader(str(file_path))
        chunks = []
        running_length = 0
        for page in reader.pages:
            page_text = (page.extract_text() or "").strip()
            if not page_text:
                continue
            remaining = max_chars - running_length
            if remaining <= 0:
                break
            snippet = page_text[:remaining]
            chunks.append(snippet)
            running_length += len(snippet)
        return "\n".join(chunks)

    raise ValueError(f"Unsupported source document format: {file_path.name}")


def validate_cluster_schema(cluster_data: dict) -> None:
    if not isinstance(cluster_data.get("ground_truth_data"), dict):
        raise ValueError("Cluster JSON is missing required 'ground_truth_data' dictionary.")

    ground_truth_data = cluster_data["ground_truth_data"]
    if not ground_truth_data:
        raise ValueError("'ground_truth_data' cannot be empty.")

    variable_name_pattern = re.compile(r"^[a-z][a-z0-9_]*$")
    for key, value in ground_truth_data.items():
        if not variable_name_pattern.match(key):
            raise ValueError(
                f"Invalid ground_truth_data key '{key}'. Keys must be human-readable snake_case variable names."
            )
        if not isinstance(value, list):
            raise ValueError(f"ground_truth_data['{key}'] must be an array/list.")

    turns = cluster_data.get("turns", [])
    for turn in turns:
        required_vars = turn.get("eval_targets", {}).get("required_variables", [])
        for var_name in required_vars:
            if var_name not in ground_truth_data:
                raise ValueError(
                    f"Turn {turn.get('turn_id')} requires variable '{var_name}' not present in ground_truth_data."
                )


def generate_cluster_json(client: OpenAI, files: Sequence[Path], example_json: str, cluster_num: int) -> dict:
    source_context = ""
    source_doc_names = []

    for file_path in files:
        source_doc_names.append(file_path.name)
        content = load_raw_document_text(file_path)
        source_context += f"### SOURCE DOCUMENT: {file_path.name}\n"
        source_context += content + "\n\n"

    user_prompt = (
        f"### Reference/Example Schema:\n{example_json}\n\n"
        f"### Raw Source Documents:\n{source_context}\n"
        f"Generate Cluster ID: FINVIS-2026-{cluster_num:03d} using the source documents: {', '.join(source_doc_names)}.\n"
        "Ensure the numbers, dates, category labels, and variable names are extracted exactly from the text above."
    )

    response = client.chat.completions.create(
        model="gemini-2.5-flash",
        messages=[
            {"role": "system", "content": SYSTEM_INSTRUCTION},
            {"role": "user", "content": user_prompt}
        ],
        temperature=0.2,
        response_format={"type": "json_object"}
    )

    parsed = json.loads(response.choices[0].message.content)
    validate_cluster_schema(parsed)
    return parsed


def main():
    os.makedirs(CLUSTERS_DIR, exist_ok=True)
    pilot_file = CLUSTERS_DIR / "pilot_cluster_001.json"

    if pilot_file.exists():
        with open(pilot_file, "r", encoding="utf-8") as f:
            exemplar_json = f.read()
    else:
        exemplar_json = "{}"

    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        print("Error: GEMINI_API_KEY environment variable is not set.")
        return

    client = OpenAI(
        api_key=api_key,
        base_url="https://generativelanguage.googleapis.com/v1beta/openai/"
    )

    existing_clusters = list(CLUSTERS_DIR.glob("cluster_*.json"))
    cluster_index_pattern = re.compile(r"^cluster_(\d+)\.json$", re.IGNORECASE)
    existing_cluster_indices = []
    for cluster_path in existing_clusters:
        match = cluster_index_pattern.match(cluster_path.name)
        if match:
            existing_cluster_indices.append(int(match.group(1)))
    start_idx = (max(existing_cluster_indices) + 1) if existing_cluster_indices else 2

    target_cluster_count = int(os.getenv("FINVIS_TARGET_CLUSTER_COUNT", "100"))
    num_existing_generated = len(existing_cluster_indices)
    num_to_generate = max(0, target_cluster_count - num_existing_generated)
    print(
        f"Starting dataset generation from raw source documents. "
        f"Generating {num_to_generate} benchmark clusters to reach {target_cluster_count}."
    )

    if num_to_generate == 0:
        print("Target cluster count already satisfied. Nothing to generate.")
        return

    for i in range(num_to_generate):
        cluster_idx = start_idx + i
        print(f"\nGenerating Cluster {cluster_idx}...")

        files = select_source_documents(RAW_DOCUMENTS_DIR)
        if not files:
            print("No raw source context files available.")
            break

        try:
            cluster_data = generate_cluster_json(client, files, exemplar_json, cluster_idx)

            output_file = CLUSTERS_DIR / f"cluster_{cluster_idx:03d}.json"
            with open(output_file, "w", encoding="utf-8") as f:
                json.dump(cluster_data, f, indent=2)
            print(f"  -> Successfully saved cluster to {output_file.name}")

        except Exception as e:
            print(f"  -> Error generating cluster {cluster_idx}: {str(e)}")

    print("\n" + "=" * 60)
    print("Cluster generation loop completed.")
    print(f"Total benchmark clusters now available: {len(list(CLUSTERS_DIR.glob('*.json')))}")


if __name__ == "__main__":
    main()
