import os
import sys
from pathlib import Path

root_dir = str(Path(__file__).resolve().parents[1])
if root_dir not in sys.path:
    sys.path.insert(0, root_dir)

from src.openai_compat import OpenAICompatClient, load_env

load_env()

print("=== LIVE VERIFICATION OF API KEYS & ENVIRONMENT ===")
print("GROQ_API_KEY:", "AVAILABLE (" + os.getenv("GROQ_API_KEY", "")[:8] + "...)" if os.getenv("GROQ_API_KEY") else "NOT SET")
print("CEREBRAS_API_KEY:", "AVAILABLE (" + os.getenv("CEREBRAS_API_KEY", "")[:8] + "...)" if os.getenv("CEREBRAS_API_KEY") else "NOT SET")
print("OPENROUTER_API_KEY:", "AVAILABLE (" + os.getenv("OPENROUTER_API_KEY", "")[:8] + "...)" if os.getenv("OPENROUTER_API_KEY") else "NOT SET")
print("====================================================\n")

# Let's test a live completion call right now on Groq models
models_to_test = [
    ("llama-3.3-70b-versatile", "https://api.groq.com/openai/v1", os.getenv("GROQ_API_KEY")),
    ("qwen/qwen3.6-27b", "https://api.groq.com/openai/v1", os.getenv("GROQ_API_KEY")),
    ("openai/gpt-oss-120b", "https://api.groq.com/openai/v1", os.getenv("GROQ_API_KEY")),
]

if os.getenv("CEREBRAS_API_KEY"):
    models_to_test.append(("gemma-4-31b", "https://api.cerebras.ai/v1", os.getenv("CEREBRAS_API_KEY")))
    models_to_test.append(("zai-glm-4.7", "https://api.cerebras.ai/v1", os.getenv("CEREBRAS_API_KEY")))

for model, base_url, key in models_to_test:
    print(f"Executing Live Call to [{model}]...")
    if not key:
        print(f"  --> Skipped: No API Key\n")
        continue
    try:
        client = OpenAICompatClient(api_key=key, base_url=base_url)
        res = client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": "Write a 1-line Python code to plot [1, 2, 3]: import matplotlib.pyplot as plt; plt.plot([1,2,3]); plt.savefig('test.png')"}],
            max_tokens=100,
            temperature=0.0
        )
        out = res.choices[0].message.content.strip()
        print(f"  --> Status: SUCCESS | Output snippet: {out[:80]}...\n")
    except Exception as e:
        print(f"  --> Status: FAILED | Error: {e}\n")
