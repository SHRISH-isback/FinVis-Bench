"""
Intent Classification Router for FinVis-Bench.
Classifies incoming visualization prompt changes into strategic execution paths.
"""

import os
import json
from src.openai_compat import OpenAICompatClient
from src.config import (
    DEFAULT_ROUTER_GROQ_MODEL,
    DEFAULT_ROUTER_OPENROUTER_MODEL,
    ROUTE_BYPASS_EXTRACTION,
    ROUTE_HYBRID_INTEGRATION,
    ROUTE_FULL_EXTRACTION
)


class IntentDiffRouter:
    def __init__(self):
        """Initializes the fast router with a hierarchical fallback framework."""
        
        # 1. Check Groq infrastructure first (Ultra-low latency, rotating client)
        if os.getenv("GROQ_API_KEY") or os.getenv("GROQ_API_KEY_2") or os.getenv("GROQ_API_KEY_3"):
            from src.groq_client import RotatingGroqClient
            self.client = RotatingGroqClient()
            self.model_name = DEFAULT_ROUTER_GROQ_MODEL
            print(f"Router initialized via Rotating Groq Client: {self.model_name}")

        # 2. Check Cerebras Inference
        elif os.getenv("CEREBRAS_API_KEY"):
            self.client = OpenAICompatClient(
                api_key=os.getenv("CEREBRAS_API_KEY"),
                base_url="https://api.cerebras.ai/v1"
            )
            self.model_name = "zai-glm-4.7"
            print(f"Router initialized via Cerebras Inference: {self.model_name}")

        # 3. Fall back to OpenRouter
        else:
            self.client = OpenAICompatClient(
                api_key=os.getenv("OPENROUTER_API_KEY"),
                base_url="https://openrouter.ai/api/v1",
                default_headers={
                    "HTTP-Referer": "https://github.com/shrish-kadam/FinVis-Bench",
                    "X-OpenRouter-Title": "FinVis-Bench Intent Router"
                }
            )
            self.model_name = DEFAULT_ROUTER_OPENROUTER_MODEL
            print(f"Router initialized via OpenRouter [Fallback]: {self.model_name}")

    def classify_intent(self, user_query: str, turn_number: int) -> dict:
        """
        Classifies incoming visualization prompts into specific architectural tracks.
        Returns a JSON dictionary containing 'route' and 'reasoning'.
        """
        system_prompt = (
            "You are a strict, low-latency API intent classifier for a financial data system.\n"
            "Analyze the user query and output a strict JSON object mapping back to one of these three strategies:\n"
            f"1. '{ROUTE_BYPASS_EXTRACTION}' - If the user is only asking for stylistic changes, colors, or themes on data they already gave you.\n"
            f"2. '{ROUTE_HYBRID_INTEGRATION}' - If the user wants to keep the old chart but add a small overlay, label, or callout text.\n"
            f"3. '{ROUTE_FULL_EXTRACTION}' - If the user wants an entirely new dataset plotted, structured filters, or a brand new chart type.\n\n"
            'Respond ONLY with a JSON object format: {"route": "STRATEGY_NAME", "reasoning": "brief text"}'
        )

        try:
            response = self.client.chat.completions.create(
                model=self.model_name,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": f"Turn {turn_number} Command: '{user_query}'"}
                ],
                response_format={"type": "json_object"},
                temperature=0.0
            )

            return json.loads(response.choices[0].message.content)

        except Exception as e:
            print(f"Routing engine warning: {str(e)}. Defaulting to safe extraction.")
            return {
                "route": ROUTE_FULL_EXTRACTION,
                "reasoning": "Fallback activated due to classification interface exception."
            }