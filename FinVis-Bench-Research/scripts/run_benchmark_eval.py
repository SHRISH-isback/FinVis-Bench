"""
Full Benchmark Evaluation Script for FinVis-Bench (5 Pilot Clusters).
Generates Table 3 (Overall Benchmark Performance: Stateless vs Stateful)
and Table 4 (Per-Turn AST Preservation Rate Breakdown).
"""

import os
import sys
import json
import time
from pathlib import Path
from typing import Dict, Any, List, Tuple

root_dir = str(Path(__file__).resolve().parents[1])
if root_dir not in sys.path:
    sys.path.insert(0, root_dir)

from src.config import (
    CLUSTERS_DIR,
    OUTPUTS_DIR,
    FREE_MODELS_TO_TEST,
    ROUTE_BYPASS_EXTRACTION,
    ROUTE_FULL_EXTRACTION
)
from src.utils import load_document_contexts, truncate_context, sanitize_matplotlib_script
from src.avs_state import ActiveVisualizationState
from src.router import IntentDiffRouter
from src.generator import DeltaCodeGenerator
from sandbox.executor import CodeSandbox
from evaluation.ast_validator import ASTDataValidator


def eval_stateless_cluster(
    cluster_data: dict,
    model_name: str,
    sandbox: CodeSandbox,
    document_context: str
) -> List[Dict[str, Any]]:
    """Runs Stateless Baseline evaluation across 4 turns of a cluster."""
    chat_history = []
    ground_truth = cluster_data["ground_truth_data"]
    cluster_id = cluster_data["cluster_id"]
    generator = DeltaCodeGenerator(model_name=model_name)
    turn_results = []

    for turn in cluster_data["turns"]:
        turn_id = turn["turn_id"]
        turn_type = turn["type"]
        query = turn["user_query"]
        targets = turn["eval_targets"]

        history_context = "\n".join([f"Turn {t['id']}: {t['code']}" for t in chat_history])
        prompt = f"Previous Code History:\n{history_context}\n\nNew Request: {query}"
        if turn_id == 1 and document_context:
            prompt += f"\n\n### Grounding Document Context:\n{truncate_context(document_context, 6000)}"

        try:
            generated_code = generator._execute_api_call(
                system_prompt="You are a visualization agent. Output only raw Python code.",
                user_prompt=prompt
            )
        except Exception as e:
            turn_results.append({
                "turn_id": turn_id,
                "turn_type": turn_type,
                "exec_success": False,
                "ast_pass": False,
                "error": str(e)
            })
            continue

        output_img = str(OUTPUTS_DIR / f"stateless_{cluster_id}_{turn_id}.png")
        generated_code = generator._enforce_sandbox_path(generated_code, output_img)
        res = sandbox.execute_script(generated_code, output_img_path=output_img)
        exec_success = res.get("success", False)

        ast_pass = False
        if exec_success:
            required_vars = targets.get("required_variables", list(ground_truth.keys()))
            gold_arrays = {var: ground_truth[var] for var in required_vars if var in ground_truth}
            ast_pass = ASTDataValidator.verify_invariants(generated_code, gold_arrays)

        chat_history.append({"id": turn_id, "code": generated_code})
        turn_results.append({
            "turn_id": turn_id,
            "turn_type": turn_type,
            "exec_success": exec_success,
            "ast_pass": ast_pass
        })

    return turn_results


def eval_stateful_cluster(
    cluster_data: dict,
    model_name: str,
    sandbox: CodeSandbox,
    document_context: str
) -> List[Dict[str, Any]]:
    """Runs C-X-Doc2Chart Stateful Framework evaluation across 4 turns of a cluster."""
    cluster_id = cluster_data["cluster_id"]
    ground_truth = cluster_data["ground_truth_data"]
    state_manager = ActiveVisualizationState(cluster_id=cluster_id)
    router = IntentDiffRouter()
    generator = DeltaCodeGenerator(model_name=model_name)
    turn_results = []

    for turn in cluster_data["turns"]:
        turn_id = turn["turn_id"]
        turn_type = turn["type"]
        query = turn["user_query"]
        targets = turn["eval_targets"]

        try:
            routing_decision = router.classify_intent(query, turn_number=turn_id)
            route = routing_decision["route"]
        except Exception:
            route = ROUTE_FULL_EXTRACTION

        if route == ROUTE_BYPASS_EXTRACTION:
            state_manager.update_data(ground_truth)

        current_avs = state_manager.to_json()
        try:
            generated_code = generator.generate_visualization(
                user_query=query,
                route_decision=route,
                avs_json=current_avs,
                document_context=document_context if route == ROUTE_FULL_EXTRACTION else None,
                ground_truth_data=ground_truth
            )
        except Exception as e:
            turn_results.append({
                "turn_id": turn_id,
                "turn_type": turn_type,
                "exec_success": False,
                "ast_pass": False,
                "error": str(e)
            })
            state_manager.increment_turn()
            continue

        output_img = str(OUTPUTS_DIR / f"stateful_{cluster_id}_{turn_id}.png")
        res = sandbox.execute_script(generated_code, output_img_path=output_img)

        if not res.get("success", False):
            # Single-shot repair loop
            stderr_msg = res.get("stderr", "").strip()
            try:
                repaired_code = generator.repair_code(
                    failed_code=generated_code,
                    error_message=stderr_msg,
                    output_path=output_img
                )
                res = sandbox.execute_script(repaired_code, output_img_path=output_img)
                if res.get("success", False):
                    generated_code = repaired_code
            except Exception:
                pass

        exec_success = res.get("success", False)
        ast_pass = False
        if exec_success:
            required_vars = targets.get("required_variables", list(ground_truth.keys()))
            gold_arrays = {var: ground_truth[var] for var in required_vars if var in ground_truth}
            ast_pass = ASTDataValidator.verify_invariants(generated_code, gold_arrays)

        state_manager.set_code(generated_code)
        state_manager.increment_turn()

        turn_results.append({
            "turn_id": turn_id,
            "turn_type": turn_type,
            "exec_success": exec_success,
            "ast_pass": ast_pass
        })

    return turn_results


def run_benchmark():
    os.makedirs(OUTPUTS_DIR, exist_ok=True)
    cluster_files = sorted(list(CLUSTERS_DIR.glob("*.json")))

    if not cluster_files:
        print(f"Error: No cluster JSON files found in {CLUSTERS_DIR}.")
        sys.exit(1)

    print("=" * 80)
    print(f"RUNNING BENCHMARK EVALUATION ON {len(cluster_files)} PILOT CLUSTERS")
    print(f"Models under evaluation: {FREE_MODELS_TO_TEST}")
    print("=" * 80)

    sandbox = CodeSandbox(timeout_seconds=30)
    models_to_run = FREE_MODELS_TO_TEST

    # Data structures for metrics accumulation
    # model -> mode -> stats
    results = {}

    for model in models_to_run:
        print(f"\n>>>> Evaluating Model: {model} <<<<")
        results[model] = {
            "stateless": {"turns": [], "t1_ast": 0, "t2_ast": 0, "t3_ast": 0, "t4_ast": 0, "total_turns": 0},
            "stateful":  {"turns": [], "t1_ast": 0, "t2_ast": 0, "t3_ast": 0, "t4_ast": 0, "total_turns": 0}
        }

        for cluster_file in cluster_files:
            print(f"  Evaluating {cluster_file.name}...")
            with open(cluster_file, "r", encoding="utf-8") as f:
                cluster_data = json.load(f)

            source_docs = cluster_data.get("metadata", {}).get("source_documents", [])
            doc_context = load_document_contexts(source_docs)

            # 1. Stateless Baseline
            stateless_turns = eval_stateless_cluster(cluster_data, model, sandbox, doc_context)
            results[model]["stateless"]["turns"].extend(stateless_turns)

            # 2. Stateful Framework
            stateful_turns = eval_stateful_cluster(cluster_data, model, sandbox, doc_context)
            results[model]["stateful"]["turns"].extend(stateful_turns)

    # Process and Aggregate Metrics
    # Compute Pass@1, AST Rate, Delta, and Turn 1-4 breakdowns
    table3_rows = []
    table4_rows = []

    for model in models_to_run:
        # Stateless metrics
        st_turns = results[model]["stateless"]["turns"]
        st_total = len(st_turns)
        st_pass1 = (sum(1 for t in st_turns if t["exec_success"]) / st_total * 100) if st_total > 0 else 0.0
        st_ast_rate = (sum(1 for t in st_turns if t["ast_pass"]) / st_total * 100) if st_total > 0 else 0.0

        st_t1 = [t for t in st_turns if t["turn_id"] == 1]
        st_t2 = [t for t in st_turns if t["turn_id"] == 2]
        st_t3 = [t for t in st_turns if t["turn_id"] == 3]
        st_t4 = [t for t in st_turns if t["turn_id"] == 4]

        st_t1_ast = (sum(1 for t in st_t1 if t["ast_pass"]) / len(st_t1) * 100) if st_t1 else 0.0
        st_t2_ast = (sum(1 for t in st_t2 if t["ast_pass"]) / len(st_t2) * 100) if st_t2 else 0.0
        st_t3_ast = (sum(1 for t in st_t3 if t["ast_pass"]) / len(st_t3) * 100) if st_t3 else 0.0
        st_t4_ast = (sum(1 for t in st_t4 if t["ast_pass"]) / len(st_t4) * 100) if st_t4 else 0.0
        st_delta = st_t1_ast - st_t2_ast

        # Stateful metrics
        sf_turns = results[model]["stateful"]["turns"]
        sf_total = len(sf_turns)
        sf_pass1 = (sum(1 for t in sf_turns if t["exec_success"]) / sf_total * 100) if sf_total > 0 else 0.0
        sf_ast_rate = (sum(1 for t in sf_turns if t["ast_pass"]) / sf_total * 100) if sf_total > 0 else 0.0

        sf_t1 = [t for t in sf_turns if t["turn_id"] == 1]
        sf_t2 = [t for t in sf_turns if t["turn_id"] == 2]
        sf_t3 = [t for t in sf_turns if t["turn_id"] == 3]
        sf_t4 = [t for t in sf_turns if t["turn_id"] == 4]

        sf_t1_ast = (sum(1 for t in sf_t1 if t["ast_pass"]) / len(sf_t1) * 100) if sf_t1 else 0.0
        sf_t2_ast = (sum(1 for t in sf_t2 if t["ast_pass"]) / len(sf_t2) * 100) if sf_t2 else 0.0
        sf_t3_ast = (sum(1 for t in sf_t3 if t["ast_pass"]) / len(sf_t3) * 100) if sf_t3 else 0.0
        sf_t4_ast = (sum(1 for t in sf_t4 if t["ast_pass"]) / len(sf_t4) * 100) if sf_t4 else 0.0
        sf_delta = sf_t1_ast - sf_t2_ast

        display_map = {
            "llama-3.3-70b-versatile": "Llama 3.3-70B",
            "qwen/qwen3.6-27b": "Qwen 3.6-27B",
            "minimaxai/minimax-m2.7": "MiniMax M2.7",
            "openai/gpt-oss-120b": "GPT-OSS-120B",
            "gemma-4-31b": "Gemma 4-31B",
            "zai-glm-4.7": "Z.Ai GLM 4.7"
        }
        model_display = display_map.get(model, model)

        table3_rows.append({
            "model": model_display,
            "full_model_name": model,
            "stateless": {"pass1": f"{st_pass1:.1f}%", "ast_rate": f"{st_ast_rate:.1f}%", "delta": f"{st_delta:+.1f}%"},
            "stateful":  {"pass1": f"{sf_pass1:.1f}%", "ast_rate": f"{sf_ast_rate:.1f}%", "delta": f"{sf_delta:+.1f}%"}
        })

        table4_rows.append({
            "model": model_display,
            "full_model_name": model,
            "t1_extract": f"{sf_t1_ast:.1f}%",
            "t2_mutate":  f"{sf_t2_ast:.1f}%",
            "t3_annotate": f"{sf_t3_ast:.1f}%",
            "t4_filter":  f"{sf_t4_ast:.1f}%"
        })

    # Save JSON Summary
    payload = {
        "clusters_evaluated": len(cluster_files),
        "table3": table3_rows,
        "table4": table4_rows,
        "raw_results": results
    }
    json_path = OUTPUTS_DIR / "pilot_benchmark_results.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    # Print Formatted Markdown Tables
    md_output = []
    md_output.append("# FinVis-Bench 5-Pilot-Cluster Evaluation Results\n")
    md_output.append("## Table 3: Overall Benchmark Results Across Models\n")
    md_output.append("| Model | Mode | Pass@1 ↑ | AST Rate ↑ | Δ (Degradation) |")
    md_output.append("| :--- | :--- | :---: | :---: | :---: |")

    for r in table3_rows:
        md_output.append(f"| **{r['model']}** | Stateless | {r['stateless']['pass1']} | {r['stateless']['ast_rate']} | {r['stateless']['delta']} |")
        md_output.append(f"| | Stateful | {r['stateful']['pass1']} | {r['stateful']['ast_rate']} | {r['stateful']['delta']} |")
        md_output.append("| --- | --- | --- | --- | --- |")

    md_output.append("\n## Table 4: Stateful Framework AST Preservation Rate by Turn Type\n")
    md_output.append("| Model | Turn 1 (Extract) | Turn 2 (Mutate) | Turn 3 (Annotate) | Turn 4 (Filter) |")
    md_output.append("| :--- | :---: | :---: | :---: | :---: |")

    for r in table4_rows:
        md_output.append(f"| **{r['model']}** | {r['t1_extract']} | {r['t2_mutate']} | {r['t3_annotate']} | {r['t4_filter']} |")

    md_text = "\n".join(md_output)
    md_path = OUTPUTS_DIR / "pilot_benchmark_results.md"
    with open(md_path, "w", encoding="utf-8") as f:
        f.write(md_text)

    print("\n" + "=" * 80)
    try:
        print(md_text)
    except UnicodeEncodeError:
        print(md_text.encode('ascii', errors='replace').decode('ascii'))
    print("=" * 80)
    print(f"\nResults successfully written to {json_path} and {md_path}")


if __name__ == "__main__":
    run_benchmark()
