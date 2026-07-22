"""
Centralized Configuration and Constants for FinVis-Bench.
"""

from pathlib import Path
import os

# Project Root Directory
ROOT_DIR = Path(__file__).resolve().parents[1]

# Path Definitions
DATA_DIR = ROOT_DIR / "data"
CLUSTERS_DIR = DATA_DIR / "clusters"
EXTRACTED_TABLES_DIR = DATA_DIR / "extracted_tables"
RAW_DOCUMENTS_DIR = DATA_DIR / "raw_documents"
OUTPUTS_DIR = ROOT_DIR / "outputs"

# Intent Classification Route Constants
ROUTE_BYPASS_EXTRACTION = "BYPASS_EXTRACTION"
ROUTE_HYBRID_INTEGRATION = "HYBRID_INTEGRATION"
ROUTE_FULL_EXTRACTION = "FULL_EXTRACTION_OR_FILTER"

VALID_ROUTES = {
    ROUTE_BYPASS_EXTRACTION,
    ROUTE_HYBRID_INTEGRATION,
    ROUTE_FULL_EXTRACTION,
}

# Sandbox Execution Settings
DEFAULT_SANDBOX_TIMEOUT = 30  # Seconds allowed for script execution before timing out

# Native Groq Hardware Models
GROQ_NATIVE_MODELS = [
    "llama-3.3-70b-versatile",
    "qwen/qwen3.6-27b",
    "openai/gpt-oss-120b",
]

# Cerebras Inference Models
CEREBRAS_MODELS = [
    "gemma-4-31b",
    "zai-glm-4.7",
]

# Benchmark Model Arrays
FREE_MODELS_TO_TEST = [
    "llama-3.3-70b-versatile",
    "qwen/qwen3.6-27b",
    "openai/gpt-oss-120b",
]

DEFAULT_GENERATOR_MODEL = "openai/gpt-oss-120b"
DEFAULT_ROUTER_GROQ_MODEL = "llama-3.3-70b-versatile"
DEFAULT_ROUTER_OPENROUTER_MODEL = "meta-llama/llama-3.3-70b-instruct"
