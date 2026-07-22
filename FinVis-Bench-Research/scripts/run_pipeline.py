"""
Main Benchmark Evaluation Pipeline Runner for FinVis-Bench.
Executes multi-turn evaluation loops across model suites and aggregates trace metrics.
"""

import os
import json
import sys
from pathlib import Path
from typing import Any, Dict, List

# Ensure root directory is in system path
root_dir = str(Path(__file__).resolve().parents[1])
if root_dir not in sys.path:
    sys.path.insert(0, root_dir)

from src.config import (
    CLUSTERS_DIR,
    OUTPUTS_DIR,
    FREE_MODELS_TO_TEST,
    ROUTE_BYPASS_EXTRACTION
)
from src.utils import load_raw_document_contexts
from src.avs_state import ActiveVisualizationState
from src.router import IntentDiffRouter
from src.generator import DeltaCodeGenerator
from sandbox.executor import CodeSandbox
from evaluation.ast_validator import ASTDataValidator
from evaluation.lmm_judge import VisualLMMJudge

visual_judge = VisualLMMJudge()


def run_evaluation_cluster(cluster_path: str, target_model: str):
    print(f"Initializing Evaluation Cluster Pass...")
    print(f"Target Model Under Test: {target_model}")
    print("─" * 60)

    with open(cluster_path, "r", encoding="utf-8") as f:
        cluster_data = json.load(f)

    cluster_id = cluster_data["cluster_id"]
    ground_truth = cluster_data["ground_truth_data"]
    target_variable_names = list(ground_truth.keys())
    source_docs = cluster_data.get("metadata", {}).get("source_documents", [])
    document_context = load_raw_document_contexts(source_docs)

    state_manager = ActiveVisualizationState(cluster_id=cluster_id)
    router = IntentDiffRouter()
    generator = DeltaCodeGenerator(model_name=target_model)
    sandbox = CodeSandbox()

    os.makedirs(OUTPUTS_DIR, exist_ok=True)

    turn_logs: List[Dict[str, Any]] = []
    all_turns_invariant_held = True
    editing_turns_invariant_held = True

    for turn in cluster_data["turns"]:
        turn_id = turn["turn_id"]
        turn_type = turn["type"]
        query = turn["user_query"]
        targets = turn["eval_targets"]
        required_vars = targets.get("required_variables", [])
        invariant_holds = False

        print(f"\n[Turn {turn_id}] Phase: {turn_type}")
        print(f"User Prompt: '{query}'")

        # Step A: Intent Classification
        routing_decision = router.classify_intent(query, turn_number=turn_id)
        route = routing_decision["route"]
        print(f"Router Path Selection -> {route}")

        # Step B: Apply Architectural Boundary Condition Rules
        if route == ROUTE_BYPASS_EXTRACTION:
            state_manager.update_data(ground_truth)

        # Step C: Code Generation
        current_avs_snapshot = state_manager.to_json()
        current_avs_snapshot["conversation_context"] = {
            "primary_source_context": document_context,
            "ground_truth_variable_contract": target_variable_names,
            "active_turn": turn_id
        }
        try:
            generated_code = generator.generate_visualization(
                user_query=query,
                route_decision=route,
                avs_json=current_avs_snapshot,
                document_context=document_context,
                ground_truth_data=ground_truth,
                target_variable_names=target_variable_names
            )
        except Exception as api_err:
            print(f"Generation Step Failed! API Error: {str(api_err)}")
            all_turns_invariant_held = False
            if turn_id > 1:
                editing_turns_invariant_held = False
            turn_logs.append({
                "turn_id": turn_id,
                "turn_type": turn_type,
                "route": route,
                "invariant_held": False,
                "execution_success": False,
                "generation_error": str(api_err)
            })
            state_manager.increment_turn()
            continue

        # Step D: Sandbox Execution
        output_image = OUTPUTS_DIR / f"{cluster_id}_turn_{turn_id}.png"
        exec_metrics = sandbox.execute_script(generated_code, output_img_path=str(output_image))

        if not exec_metrics["success"]:
            print(f"Execution Crash! Stderr: {exec_metrics['stderr']}")
            print("--- CRASHED CODE BLOCK ---")
            print(generated_code)
            print("──────────────────────────")
            all_turns_invariant_held = False
            if turn_id > 1:
                editing_turns_invariant_held = False
            turn_logs.append({
                "turn_id": turn_id,
                "turn_type": turn_type,
                "route": route,
                "invariant_held": False,
                "execution_success": False,
                "output_image": str(output_image),
                "stderr": exec_metrics.get("stderr", "")
            })
            state_manager.set_code(generated_code)
            state_manager.increment_turn()
            continue
        else:
            print(f"Code compiled cleanly. Chart saved to: {output_image}")

        # Step E: AST Invariant Evaluation Check on every turn
        invariant_holds = ASTDataValidator.verify_invariants(generated_code, ground_truth)
        if invariant_holds:
            print("AST Data Gate: PASS. Variable contract preserved for this turn.")
        else:
            print("AST Data Gate: FAIL! Variable contract broken for this turn.")
            all_turns_invariant_held = False
            if turn_id > 1:
                editing_turns_invariant_held = False

        if targets.get("immutable_data_lock", False) or turn_id == 1:
            print("👁️ Launching Visual LMM Judge Gate...")
            visual_metrics = visual_judge.evaluate_chart_alignment(
                image_path=str(output_image),
                user_query=query,
                turn_targets=targets
            )
            print(f"Visual Alignment Score: {visual_metrics.get('score', 0) * 100}%")
            print(f"Judge Critique: {visual_metrics.get('critique', '')}")

        turn_logs.append({
            "turn_id": turn_id,
            "turn_type": turn_type,
            "route": route,
            "required_variables": required_vars,
            "invariant_held": invariant_holds,
            "execution_success": True,
            "output_image": str(output_image)
        })

        state_manager.set_code(generated_code)
        state_manager.increment_turn()

    # Export execution history trace logs for paper evaluations
    log_file = OUTPUTS_DIR / f"{cluster_id}_{target_model.replace('/', '_')}_trace.json"
    trace_payload = {
        "cluster_id": cluster_id,
        "model": target_model,
        "target_variable_contract": target_variable_names,
        "preserved_contract_all_turns": all_turns_invariant_held,
        "preserved_contract_all_editing_turns": editing_turns_invariant_held,
        "turn_logs": turn_logs,
        "state_history": state_manager.history
    }
    with open(log_file, "w", encoding="utf-8") as f:
        json.dump(trace_payload, f, indent=4)
    print(f"\nRun Complete. Structural execution trace metrics written to: {log_file}\n")


def main():
    cluster_files = sorted(list(CLUSTERS_DIR.glob("*.json")))

    if cluster_files:
        print("Starting multi-model benchmark validation on free tier infra...")
        print(f"Found {len(cluster_files)} cluster file(s) for evaluation: {[f.name for f in cluster_files]}\n")

        for model in FREE_MODELS_TO_TEST:
            print("=" * 80)
            print(f"RUNNING BENCHMARK EVAL FOR TRACK: {model}")
            print("=" * 80)

            for cluster_file in cluster_files:
                print(f"\nProcessing Cluster File: {cluster_file.name}")
                try:
                    run_evaluation_cluster(cluster_path=str(cluster_file), target_model=model)
                except Exception as e:
                    print(f"Aborted pipeline trace loop for {model} on {cluster_file.name}: {str(e)}")

        print("All target benchmark loops finalized successfully!")
    else:
        print(f"Error: No cluster JSON files found in {CLUSTERS_DIR}. Please run dataset generation first.")


if __name__ == "__main__":
    main()