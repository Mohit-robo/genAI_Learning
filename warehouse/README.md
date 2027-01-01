# Warehouse agent lab

Investigate a six-unit inventory variance for a synthetic SKU. The notebook uses the OpenAI Agents SDK, Gemma through Google's OpenAI-compatible endpoint, and MLflow for tracing and versioning. The stock-count probe and full investigation have separate checks. [OpenAI Agents SDK](https://openai.github.io/openai-agents-python/) · [Gemini compatibility](https://ai.google.dev/gemini-api/docs/openai)

From the repository root, set up Python 3.12 and start MLflow in the first terminal. These commands use Bash.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r warehouse/requirements.txt
mkdir -p warehouse/.mlflow
python -m mlflow server --host 127.0.0.1 --port 5000 \
  --backend-store-uri sqlite:///warehouse/.mlflow/tracking.db \
  --artifacts-destination warehouse/.mlflow/artifacts
```

In a second terminal, from the repository root, register the notebook's pinned prompts and skills. Set your Gemini key before starting Jupyter. The input prompt hides the key as you type. [Gemini API keys](https://ai.google.dev/gemini-api/docs/api-key)

```bash
source .venv/bin/activate
python warehouse/seed_registry.py
read -rsp 'Gemini API key: ' GEMINI_API_KEY
printf '\n'
export GEMINI_API_KEY
python -m jupyterlab warehouse/01_inventory_shrink.ipynb
```

On Windows, use `py -3.12 -m venv .venv`, activate with `.venv\Scripts\Activate.ps1` in PowerShell, and set `GEMINI_API_KEY` in that shell before launching Jupyter. Use the same Python and MLflow commands.

Run Steps 0–3 and the Gemma client cell. Try the stock-count probe first. Watch its trace under the `warehouse-inventory-shrink` experiment at [localhost:5000](http://127.0.0.1:5000). The seed command can be rerun against the same store.

In the initial cloud trials, the structured investigation sometimes timed out or answered without calling the tools. A matched first-request replay used 274 input tokens in both formats. Plain text requested the stock-count tool, while the structured response finished without a tool call. A successful probe therefore validates the tool connection. The full investigation needs to retrieve and cite all three records to pass.
