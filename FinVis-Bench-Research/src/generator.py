"""
Visualization Code Generation Engine for FinVis-Bench.
Handles prompt assembly, frontier model routing, and code post-processing.
"""

import os
import re
import json
from typing import Dict, Any, Optional, List
from src.openai_compat import OpenAICompatClient
from src.config import (
    GROQ_NATIVE_MODELS,
    CEREBRAS_MODELS,
    ROUTE_BYPASS_EXTRACTION,
    ROUTE_HYBRID_INTEGRATION
)
from src.utils import clean_code_block, truncate_context, sanitize_matplotlib_script


class DeltaCodeGenerator:
    def __init__(self, model_name: str):
        """
        Initializes the generation core for a targeted model.
        Supports multi-provider routing across Cerebras, Groq, and OpenRouter.
        """
        self.model_name = model_name

        if model_name in CEREBRAS_MODELS or "gemma-4" in model_name or "zai-glm" in model_name:
            self.client = OpenAICompatClient(
                api_key=os.getenv("CEREBRAS_API_KEY"),
                base_url="https://api.cerebras.ai/v1"
            )
            print(f"Generator routing {model_name} via Cerebras Inference")

        elif model_name in GROQ_NATIVE_MODELS or "llama-3.3" in model_name or "gpt-oss" in model_name:
            from src.groq_client import RotatingGroqClient
            self.client = RotatingGroqClient()
            print(f"Generator routing {model_name} via Rotating Groq Client")

        else:
            # Fallback for open-source layers via OpenRouter
            self.client = OpenAICompatClient(
                api_key=os.getenv("OPENROUTER_API_KEY"),
                base_url="https://openrouter.ai/api/v1"
            )
            print(f"Generator routing {model_name} via OpenRouter [Fallback]")

    def generate_visualization(
        self,
        user_query: str,
        route_decision: str,
        avs_json: dict,
        document_context: Optional[str] = None,
        ground_truth_data: Optional[Dict[str, Any]] = None,
        target_variable_names: Optional[List[str]] = None
    ) -> str:
        """
        Assembles prompt strategy, calls the model, and enforces output file path mapping.
        """
        avs_data = self._parse_avs_json(avs_json)
        cluster_id = avs_data.get("cluster_id", "FINVIS-2026-001")

        turn_id = avs_data.get("turn_id")
        if turn_id is None:
            current_turn = avs_data.get("current_turn")
            if current_turn is not None:
                turn_id = current_turn + 1
            else:
                history = avs_data.get("history", [])
                turn_id = len(history) + 1 if isinstance(history, (list, dict)) else 1

        expected_output_path = f"outputs/{cluster_id}_turn_{turn_id}.png"
        turn_one_contract = self._build_turn_one_contract(
            ground_truth_data,
            avs_data,
            turn_id,
            target_variable_names
        )

        structural_guardrails = (
            "CRITICAL EXECUTION CONSTRAINTS:\n"
            "1. Output ONLY valid, executable Python code wrapped within a single ```python ... ``` block.\n"
            "2. Never include conversational explanations, notes, markdown lists, or commentary.\n"
            "3. You are RESTRICTED to matplotlib and seaborn only.\n"
            "4. Every output script must be fully self-contained. NEVER use ellipses ('...') or placeholders.\n"
            "5. Always include the following backend enforcement snippet at the absolute top of your code:\n"
            "   import warnings\n"
            "   import matplotlib\n"
            "   warnings.filterwarnings('ignore')\n"
            "   matplotlib.use('Agg')\n"
            f"6. You MUST save the chart to: {expected_output_path}\n"
        )

        if route_decision == ROUTE_BYPASS_EXTRACTION:
            system_instruction = (
                f"You are a specialized code editing agent.\n\n{structural_guardrails}\n"
                "SECURITY INVARIANT: Retain original numerical data variables and vectors."
            )
            user_payload = f"### State Context:\n{json.dumps(avs_data, indent=2)}\n\n### Adjustments:\n'{user_query}'"

        elif route_decision == ROUTE_HYBRID_INTEGRATION:
            system_instruction = (
                f"You are an expert document visualization agent.\n\n{structural_guardrails}\n"
                "Redefine all underlying original vectors to maintain variable scope integrity."
            )
            user_payload = f"### State Context:\n{json.dumps(avs_data, indent=2)}\n\n### Target Annotation:\n'{user_query}'"

        else:  # ROUTE_FULL_EXTRACTION
            system_instruction = f"You are a senior data visualization engineer.\n\n{structural_guardrails}"
            user_payload = f"### Command:\n'{user_query}'\n\n### Source Context:\n{json.dumps(avs_data, indent=2)}"
            if document_context:
                user_payload += f"\n\n### Grounding Document Context:\n{truncate_context(document_context, 6000)}"

        if turn_one_contract:
            system_instruction = f"{system_instruction}\n\n{turn_one_contract}"

        # Generate code from target LLM
        generated_code = self._execute_api_call(system_instruction, user_payload)

        # Force correct paths and non-blocking matplotlib setup before returning
        cleaned_code = self._enforce_sandbox_path(generated_code, expected_output_path)
        return sanitize_matplotlib_script(cleaned_code)

    def repair_code(self, failed_code: str, error_message: str, output_path: str) -> str:
        """
        Single-shot code repair loop: feeds the broken code and its traceback
        back to the model and asks it to produce a fixed, complete script.
        """
        repair_system = (
            "You are a Python debugging agent. You will receive a script that failed "
            "during execution along with its traceback. Output ONLY a complete, fixed "
            "Python script wrapped in a single ```python ... ``` block.\n"
            "RULES:\n"
            "1. Fix ONLY the error described in the traceback.\n"
            "2. Do NOT change any data values, variable names, or chart logic.\n"
            "3. The script must be entirely self-contained (no placeholders or ellipses).\n"
            "4. Include 'import matplotlib; matplotlib.use(\"Agg\")' at the absolute top.\n"
            f"5. Save the chart to: {output_path}\n"
        )
        repair_prompt = (
            f"### Failed Script:\n```python\n{failed_code}\n```\n\n"
            f"### Error Traceback:\n```\n{error_message}\n```\n\n"
            "Please output the complete fixed script."
        )
        repaired = self._execute_api_call(repair_system, repair_prompt)
        cleaned_repaired = self._enforce_sandbox_path(repaired, output_path)
        return sanitize_matplotlib_script(cleaned_repaired)

    def _parse_avs_json(self, avs_json: Any) -> Dict[str, Any]:
        if isinstance(avs_json, dict):
            return avs_json
        if isinstance(avs_json, str):
            parsed = json.loads(avs_json)
            if not isinstance(parsed, dict):
                raise ValueError("AVS JSON payload must decode to a dictionary.")
            return parsed
        raise TypeError("avs_json must be a dict or a JSON string.")

    def _build_turn_one_contract(
        self,
        ground_truth_data: Optional[Dict[str, Any]],
        avs_data: Dict[str, Any],
        turn_id: int,
        target_variable_names: Optional[List[str]] = None
    ) -> str:
        if turn_id != 1:
            return ""

        variable_names = self._extract_ground_truth_variable_names(
            ground_truth_data,
            avs_data,
            target_variable_names
        )
        if not variable_names:
            raise ValueError(
                "Turn 1 requires ground_truth_data keys for contract binding, but none were found."
            )

        variable_names_list = json.dumps(variable_names, ensure_ascii=True)
        return (
            "CRITICAL CODING CONTRACT:\n"
            "You must extract the target metrics from the document context and store them inside these exact Python variables:\n"
            f"{variable_names_list}\n"
            "Do not use any other variable names for these raw data arrays. "
            "You must plot your charts using these bound variable names directly."
        )

    def _extract_ground_truth_variable_names(
        self,
        ground_truth_data: Optional[Dict[str, Any]],
        avs_data: Dict[str, Any],
        target_variable_names: Optional[List[str]] = None
    ) -> List[str]:
        if isinstance(target_variable_names, list) and target_variable_names:
            variable_names = [str(name) for name in target_variable_names]
        else:
            variable_names = []

        source = ground_truth_data
        if not variable_names and source is None:
            source = avs_data.get("ground_truth_data")
        if not variable_names and (not isinstance(source, dict) or not source):
            data_layer = avs_data.get("data_layer", {})
            source = data_layer if isinstance(data_layer, dict) else {}
        if not variable_names:
            variable_names = list(source.keys())
        python_identifier = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
        invalid_names = [name for name in variable_names if not python_identifier.match(str(name))]
        if invalid_names:
            raise ValueError(
                f"Invalid ground-truth variable names for prompt binding: {invalid_names}"
            )

        return [str(name) for name in variable_names]

    def _execute_api_call(self, system_prompt: str, user_prompt: str) -> str:
        response = self.client.chat.completions.create(
            model=self.model_name,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt}
            ],
            temperature=0.0,
            max_tokens=4096
        )
        raw_output = response.choices[0].message.content
        cleaned = clean_code_block(raw_output)
        if not cleaned.strip():
            print("\n⚠️ WARNING: Cleaned code block is empty! Raw model output was:")
            print("--- RAW MODEL OUTPUT ---")
            print(raw_output)
            print("────────────────────────\n")
        return cleaned

    def _enforce_sandbox_path(self, code: str, target_path: str) -> str:
        """Removes model-invented save paths and enforces exact output targets."""
        clean_target_path = str(target_path).replace("\\", "/")
        replacement = f"plt.savefig('{clean_target_path}', dpi=150, bbox_inches='tight')"
        savefig_pattern = r"plt\.savefig\((?:[^)(]+|\([^)(]*\))*\)"
        if re.search(savefig_pattern, code, flags=re.IGNORECASE):
            clean_code = re.sub(savefig_pattern, lambda m: replacement, code, flags=re.IGNORECASE)
        else:
            clean_code = code + f"\n\n# Dynamic Sandbox Destination Mapping\n{replacement}\n"
        return clean_code