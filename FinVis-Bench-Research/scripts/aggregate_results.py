"""
Results aggregation script for FinVis-Bench.
Reads trace JSON files from outputs/ and computes publishable metrics:
- Pass@1 Rate (Sandbox Executability)
- AST Preservation Rate (Data Invariant Checking)
- Multi-Turn Degradation Rate (Delta)
- Per-model and per-turn breakdowns
"""

import json
import csv
import sys
from pathlib import Path
from collections import defaultdict

root_dir = str(Path(__file__).resolve().parents[1])
if root_dir not in sys.path:
    sys.path.insert(0, root_dir)

from src.config import OUTPUTS_DIR


def load_trace_files(output_dir: Path) -> list:
    """Loads all trace JSON files from the outputs directory."""
    traces = []
    for trace_file in sorted(output_dir.glob("*_trace.json")):
        try:
            with open(trace_file, "r", encoding="utf-8") as f:
                data = json.load(f)

            if isinstance(data, dict) and "turn_logs" in data:
                traces.append({
                    "file": trace_file.name,
                    "cluster_id": data.get("cluster_id", "unknown"),
                    "model": data.get("model", "unknown"),
                    "turn_logs": data["turn_logs"],
                    "preserved_all": data.get("preserved_contract_all_turns", False),
                    "preserved_editing": data.get("preserved_contract_all_editing_turns", False),
                    "format": "new"
                })
            elif isinstance(data, list):
                parts = trace_file.stem.split("_", 1)
                cluster_id = parts[0] if parts else "unknown"
                model_name = parts[1].replace("_trace", "") if len(parts) > 1 else "unknown"
                traces.append({
                    "file": trace_file.name,
                    "cluster_id": cluster_id,
                    "model": model_name,
                    "state_history": data,
                    "format": "old"
                })
        except (json.JSONDecodeError, Exception) as e:
            print(f"Warning: Could not parse {trace_file.name}: {e}")

    return traces


def compute_metrics(traces: list) -> dict:
    """Computes per-model aggregate metrics from trace data."""
    model_metrics = defaultdict(lambda: {
        "total_turns": 0,
        "execution_successes": 0,
        "ast_checks": 0,
        "ast_passes": 0,
        "turn_scores": defaultdict(lambda: {"total": 0, "passed_exec": 0, "passed_ast": 0}),
        "clusters_evaluated": 0
    })

    for trace in traces:
        model = trace["model"]
        metrics = model_metrics[model]
        metrics["clusters_evaluated"] += 1

        if trace["format"] == "new" and "turn_logs" in trace:
            for turn_log in trace["turn_logs"]:
                turn_id = turn_log.get("turn_id", 0)

                metrics["total_turns"] += 1
                metrics["turn_scores"][turn_id]["total"] += 1

                if turn_log.get("execution_success", False):
                    metrics["execution_successes"] += 1
                    metrics["turn_scores"][turn_id]["passed_exec"] += 1

                if "invariant_held" in turn_log:
                    metrics["ast_checks"] += 1
                    if turn_log["invariant_held"]:
                        metrics["ast_passes"] += 1
                        metrics["turn_scores"][turn_id]["passed_ast"] += 1

        elif trace["format"] == "old":
            events = trace.get("state_history", [])
            code_compiled_events = [e for e in events if e.get("event") == "code_compiled"]
            metrics["total_turns"] += len(code_compiled_events)

    return dict(model_metrics)


def print_results_table(model_metrics: dict):
    """Prints a formatted results table to console."""
    print("\n" + "=" * 90)
    print("FINVIS-BENCH AGGREGATED RESULTS")
    print("=" * 90)

    header = f"{'Model':<30} {'Clusters':>8} {'Turns':>6} {'Pass@1':>8} {'AST Rate':>10} {'Delta':>8}"
    print(header)
    print("-" * 90)

    for model, metrics in sorted(model_metrics.items()):
        total = metrics["total_turns"]
        exec_success = metrics["execution_successes"]
        ast_checks = metrics["ast_checks"]
        ast_passes = metrics["ast_passes"]
        clusters = metrics["clusters_evaluated"]

        pass_at_1 = f"{(exec_success/total)*100:.1f}%" if total > 0 else "N/A"
        ast_rate = f"{(ast_passes/ast_checks)*100:.1f}%" if ast_checks > 0 else "N/A"

        t1 = metrics["turn_scores"].get(1, {})
        t2 = metrics["turn_scores"].get(2, {})
        t1_ast = t1.get("passed_ast", 0) / max(t1.get("total", 1), 1)
        t2_ast = t2.get("passed_ast", 0) / max(t2.get("total", 1), 1)
        delta = t1_ast - t2_ast
        delta_str = f"{delta*100:+.1f}%" if t1.get("total", 0) > 0 and t2.get("total", 0) > 0 else "N/A"

        print(f"{model:<30} {clusters:>8} {total:>6} {pass_at_1:>8} {ast_rate:>10} {delta_str:>8}")

    print("=" * 90)

    print("\nPER-TURN BREAKDOWN (AST Preservation Rate)")
    print("-" * 70)
    header2 = f"{'Model':<30} {'Turn 1':>8} {'Turn 2':>8} {'Turn 3':>8} {'Turn 4':>8}"
    print(header2)
    print("-" * 70)

    for model, metrics in sorted(model_metrics.items()):
        row = f"{model:<30}"
        for turn_id in [1, 2, 3, 4]:
            t = metrics["turn_scores"].get(turn_id, {})
            total = t.get("total", 0)
            passed = t.get("passed_ast", 0)
            if total > 0:
                row += f" {(passed/total)*100:>7.1f}%"
            else:
                row += f" {'N/A':>7}"
        print(row)

    print("-" * 70)


def export_csv(model_metrics: dict, output_path: Path):
    """Exports results as CSV for paper import."""
    with open(output_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["Model", "Clusters", "Total Turns", "Pass@1 (%)", "AST Rate (%)", "Delta (%)"])

        for model, metrics in sorted(model_metrics.items()):
            total = metrics["total_turns"]
            exec_success = metrics["execution_successes"]
            ast_checks = metrics["ast_checks"]
            ast_passes = metrics["ast_passes"]
            clusters = metrics["clusters_evaluated"]

            pass_at_1 = round((exec_success/total)*100, 1) if total > 0 else ""
            ast_rate = round((ast_passes/ast_checks)*100, 1) if ast_checks > 0 else ""

            t1 = metrics["turn_scores"].get(1, {})
            t2 = metrics["turn_scores"].get(2, {})
            t1_ast = t1.get("passed_ast", 0) / max(t1.get("total", 1), 1)
            t2_ast = t2.get("passed_ast", 0) / max(t2.get("total", 1), 1)
            delta = round((t1_ast - t2_ast)*100, 1) if t1.get("total", 0) > 0 and t2.get("total", 0) > 0 else ""

            writer.writerow([model, clusters, total, pass_at_1, ast_rate, delta])

    print(f"\nCSV exported to: {output_path}")


def main():
    if not OUTPUTS_DIR.exists():
        print(f"Error: {OUTPUTS_DIR} directory not found.")
        return

    traces = load_trace_files(OUTPUTS_DIR)

    if not traces:
        print("No trace files found in outputs/. Run the pipeline first.")
        return

    print(f"Loaded {len(traces)} trace files.")

    model_metrics = compute_metrics(traces)
    print_results_table(model_metrics)

    csv_path = OUTPUTS_DIR / "aggregated_results.csv"
    export_csv(model_metrics, csv_path)

    json_path = OUTPUTS_DIR / "aggregated_results.json"
    serializable = {}
    for model, metrics in model_metrics.items():
        serializable[model] = {
            "total_turns": metrics["total_turns"],
            "execution_successes": metrics["execution_successes"],
            "ast_checks": metrics["ast_checks"],
            "ast_passes": metrics["ast_passes"],
            "clusters_evaluated": metrics["clusters_evaluated"],
            "turn_scores": {str(k): dict(v) for k, v in metrics["turn_scores"].items()}
        }

    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(serializable, f, indent=2)

    print(f"JSON summary exported to: {json_path}")


if __name__ == "__main__":
    main()
