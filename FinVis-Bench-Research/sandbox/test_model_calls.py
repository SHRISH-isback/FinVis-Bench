import os
import sys
from pathlib import Path

root_dir = str(Path(__file__).resolve().parents[1])
if root_dir not in sys.path:
    sys.path.insert(0, root_dir)

from src.openai_compat import OpenAICompatClient

def load_env():
    env_file = Path(root_dir) / ".env"
    if env_file.exists():
        with open(env_file, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line and not line.startswith("#") and "=" in line:
                    k, v = line.split("=", 1)
                    if v.strip():
                        os.environ[k.strip()] = v.strip()

load_env()

groq_key = os.getenv("GROQ_API_KEY")
openrouter_key = os.getenv("OPENROUTER_API_KEY")
cerebras_key = os.getenv("CEREBRAS_API_KEY")

print("--- ENV CHECK ---")
print(f"GROQ_API_KEY: {'Present (' + groq_key[:6] + '...)' if groq_key else 'MISSING'}")
print(f"OPENROUTER_API_KEY: {'Present (' + openrouter_key[:6] + '...)' if openrouter_key else 'MISSING'}")
print(f"CEREBRAS_API_KEY: {'Present (' + cerebras_key[:6] + '...)' if cerebras_key else 'MISSING'}")
print("-----------------\n")

models_to_test = [
    ("google/gemma-3-27b-it:free", "openrouter", "https://openrouter.ai/api/v1", openrouter_key),
    ("qwen/qwen-2.5-coder-32b-instruct:free", "openrouter", "https://openrouter.ai/api/v1", openrouter_key),
    ("meta-llama/llama-3.3-70b-instruct:free", "openrouter", "https://openrouter.ai/api/v1", openrouter_key),
]

for model, provider, base_url, key in models_to_test:
    print(f"Testing [{model}] via [{provider}]...")
    if not key:
        print(f"  [MISSING KEY] API Key missing for {provider}\n")
        continue
    try:
        client = OpenAICompatClient(api_key=key, base_url=base_url)
        res = client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": "Return the number 42."}],
            max_tokens=20,
            temperature=0.0
        )
        ans = res.choices[0].message.content.strip()
        print(f"  [OK SUCCESS]: {ans[:60]}\n")
    except Exception as e:
        print(f"  [ERROR]: {e}\n")
