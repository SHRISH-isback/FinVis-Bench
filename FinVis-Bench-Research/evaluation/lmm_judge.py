"""
Visual LMM Judge Agent for FinVis-Bench.
Visually inspects chart images and grades layout, labels, and annotations.
"""

import os
import json
import base64
from typing import Dict, Any, Optional
from dotenv import load_dotenv
try:
    from openai import OpenAI
except ImportError:
    from openai._client import OpenAI

load_dotenv()


class VisualLMMJudge:
    def __init__(self, judge_model: Optional[str] = None):
        """
        Initializes the vision-capable validation agent.
        Supports paid/local VLM configurations via env overrides:
        - JUDGE_API_KEY
        - JUDGE_BASE_URL
        - JUDGE_MODEL
        Defaults to gpt-4o (OpenAI) or gemma-4-31b (Cerebras) fallback.
        """
        self.judge_model = judge_model or os.getenv("JUDGE_MODEL", "gemma-4-31b")
        judge_key = os.getenv("JUDGE_API_KEY")
        judge_base_url = os.getenv("JUDGE_BASE_URL")

        if judge_key and judge_base_url:
            self.client = OpenAI(api_key=judge_key, base_url=judge_base_url)
            print(f"Visual Judge initialized via Custom Endpoint: {self.judge_model}")
        elif os.getenv("CEREBRAS_API_KEY"):
            self.client = OpenAI(
                api_key=os.getenv("CEREBRAS_API_KEY"),
                base_url="https://api.cerebras.ai/v1"
            )
            if not judge_model:
                self.judge_model = "gemma-4-31b"
            print(f"Visual Judge initialized via Cerebras API: {self.judge_model}")
        elif os.getenv("OPENAI_API_KEY"):
            self.client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
            if not judge_model:
                self.judge_model = "gpt-4o"
            print(f"Visual Judge initialized via OpenAI API: {self.judge_model}")
        else:
            raise ValueError(
                "No valid API configuration found for VisualLMMJudge. "
                "Please set CEREBRAS_API_KEY, OPENAI_API_KEY, or JUDGE_API_KEY/JUDGE_BASE_URL."
            )

    def _encode_image_to_base64(self, image_path: str) -> str:
        """Converts local chart PNG files to base64 strings for API transport."""
        if not os.path.exists(image_path):
            raise FileNotFoundError(f"Target chart artifact not found at: {image_path}")
        with open(image_path, "rb") as image_file:
            return base64.b64encode(image_file.read()).decode("utf-8")

    def evaluate_chart_alignment(self, image_path: str, user_query: str, turn_targets: dict) -> Dict[str, Any]:
        """
        Visually inspects the output image and scores compliance 
        with chart formatting, labeling, and explicit annotation requirements.
        """
        try:
            base64_image = self._encode_image_to_base64(image_path)
        except Exception as e:
            return {
                "visual_pass": False,
                "score": 0.0,
                "critique": f"Visual evaluation aborted during image encoding: {str(e)}",
                "reason": f"Missing chart image artifact: {str(e)}"
            }

        system_instruction = (
            "You are an expert peer-reviewer grading data visualization alignments for an academic ML benchmark.\n"
            "Your task is to critically inspect a generated chart image and determine if it accurately fulfills "
            "the user's layout commands and structural constraints.\n\n"
            "Evaluate across these dimensions:\n"
            "1. Chart Type Match: Is it the exact requested configuration?\n"
            "2. Label Accuracy: Are company names, dates, units, and axes titles correctly displayed?\n"
            "3. Contextual Annotations: If requested, is the annotation box visible on the canvas?\n\n"
            "You MUST respond with a valid JSON object matching this schema exactly:\n"
            "{\n"
            '  "chart_type_correct": true | false,\n'
            '  "labels_correct": true | false,\n'
            '  "annotations_correct": true | false,\n'
            '  "score": 0.0 to 1.0,\n'
            '  "critique": "A brief assessment of what is visually missing or incorrect."\n'
            "}"
        )

        user_prompt = (
            f"### Original User Instruction:\n'{user_query}'\n\n"
            f"### Target Verification Constraints:\n{json.dumps(turn_targets, indent=2)}\n\n"
            "Inspect the attached chart image and provide your final evaluation metrics."
        )

        try:
            response = self.client.chat.completions.create(
                model=self.judge_model,
                messages=[
                    {"role": "system", "content": system_instruction},
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": user_prompt},
                            {
                                "type": "image_url",
                                "image_url": {
                                    "url": f"data:image/png;base64,{base64_image}"
                                }
                            }
                        ]
                    }
                ],
                response_format={"type": "json_object"},
                temperature=0.0
            )

            return json.loads(response.choices[0].message.content)

        except Exception as e:
            return {
                "visual_pass": False,
                "score": 0.0,
                "critique": f"Visual evaluation aborted due to API error: {str(e)}",
                "reason": f"LMM communication exception: {str(e)}"
            }