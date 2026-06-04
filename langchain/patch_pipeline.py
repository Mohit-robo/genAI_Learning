"""
patch_pipeline.py
-----------------
Patches pipeline.ipynb to fix the Groq tool_use_failed BadRequestError.

Root cause: create_agent's response_format= forces structured output via a hidden
schema tool. When real tools are also bound, Groq's qwen3-32b tries to answer in
plain text and the validator rejects it with:
    BadRequestError 400 – tool_use_failed

Fix: two-phase pipeline
  Phase 1 – data_agent  (tools + memory, NO response_format)  → free-text answer
  Phase 2 – report_model (with_structured_output, NO tools)   → ResearchReport

Run: python patch_pipeline.py
"""
import json
from pathlib import Path

NB_PATH = Path(__file__).parent / "pipeline.ipynb"

# ---------------------------------------------------------------------------
# New / replacement cell sources
# ---------------------------------------------------------------------------

# Section 6 markdown – explains the two-phase design
MD_S6 = [
    "---\n",
    "## 6. Full Agent with Memory + Summarisation Middleware\n",
    "\n",
    "All previous layers converge here.\n",
    "\n",
    "**Why two phases?** Groq (and several other providers) cannot simultaneously honour\n",
    "tool-call mode and forced structured-output mode in a single request — the model\n",
    "starts answering in plain text and the schema validator rejects it (`tool_use_failed`).  \n",
    "The clean fix keeps the concerns separate:\n",
    "\n",
    "```\n",
    "Phase 1 – data_agent  (tools + memory, plain-text reply)\n",
    "    ↓ raw_answer (str)\n",
    "Phase 2 – report_model (with_structured_output, no tools)\n",
    "    ↓ ResearchReport (Pydantic)\n",
    "```\n",
    "\n",
    "- **`create_agent`** — tools + `InMemorySaver` (no `response_format`)\n",
    "- **`SummarizationMiddleware`** — compresses history when token budget exceeded\n",
    "- **`model.with_structured_output`** — converts free-text answer to validated schema\n",
]

# Agent + report model initialisation cell
CODE_INIT = [
    "from langchain.agents import create_agent\n",
    "from langchain.agents.middleware import SummarizationMiddleware\n",
    "from langgraph.checkpoint.memory import InMemorySaver\n",
    "\n",
    "# --- Phase 1: data_agent ---------------------------------------------------\n",
    "# Tools ONLY. No response_format — avoids the Groq tool_use_failed error\n",
    "# that occurs when structured output and tool-calling coexist in one request.\n",
    "data_agent = create_agent(\n",
    "    model=model,\n",
    "    tools=TOOLS,\n",
    "    checkpointer=InMemorySaver(),   # memory scoped by thread_id\n",
    "    middleware=[\n",
    "        SummarizationMiddleware(\n",
    "            model=model,\n",
    "            trigger=(\"tokens\", 1200),  # compress when context > 1 200 tokens\n",
    "            keep=(\"tokens\", 400),      # keep 400 tokens of recent context\n",
    "        )\n",
    "    ],\n",
    "    # NOTE: no response_format here — that belongs in Phase 2\n",
    ")\n",
    "\n",
    "# --- Phase 2: report_model -------------------------------------------------\n",
    "# Structured output ONLY. No tools — takes the free-text answer from Phase 1\n",
    "# and converts it into a validated ResearchReport Pydantic object.\n",
    "report_model = model.with_structured_output(ResearchReport)\n",
    "\n",
    "# Thread config — each unique thread_id is an isolated conversation session\n",
    "config = {\"configurable\": {\"thread_id\": \"research-session-01\"}}\n",
]

# ask() function + Turn 1
CODE_ASK = [
    "SYSTEM_PROMPT = (\n",
    "    \"You are a research assistant. Call the available tools to gather real data, \"\n",
    "    \"then write a thorough plain-text answer grounded in those results.\"\n",
    ")\n",
    "\n",
    "def ask(query: str, cfg: dict = config) -> ResearchReport:\n",
    "    \"\"\"Two-phase pipeline: tool agent → structured output model.\"\"\"\n",
    "    # --- Phase 1: gather data with tools (free-text answer) ---------------\n",
    "    raw_response = data_agent.invoke(\n",
    "        {\"messages\": [\n",
    "            SystemMessage(SYSTEM_PROMPT),\n",
    "            HumanMessage(query),\n",
    "        ]},\n",
    "        cfg,\n",
    "    )\n",
    "    # The agent's final answer is in the last AIMessage\n",
    "    raw_answer: str = raw_response[\"messages\"][-1].content\n",
    "    print(\"[Phase 1 raw]\\n\", raw_answer[:300], \"...\\n\")\n",
    "\n",
    "    # --- Phase 2: convert free-text → structured ResearchReport -----------\n",
    "    report: ResearchReport = report_model.invoke(\n",
    "        [\n",
    "            SystemMessage(\n",
    "                \"Convert the following research answer into a ResearchReport. \"\n",
    "                \"Preserve all facts. Do not add information not present in the answer.\"\n",
    "            ),\n",
    "            HumanMessage(raw_answer),\n",
    "        ]\n",
    "    )\n",
    "    return report\n",
    "\n",
    "\n",
    "# Turn 1 — weather + currency query\n",
    "r1 = ask(\"What is the weather in Tokyo and New York? Also convert 500 USD to EUR.\")\n",
    "print(\"=== Turn 1 ===\")\n",
    "print(r1.model_dump_json(indent=2))\n",
]

# Turn 2
CODE_TURN2 = [
    "# Turn 2 — topic research; memory in data_agent carries over via thread_id\n",
    "r2 = ask(\"Now research renewable energy trends and how they relate to Tokyo's weather patterns.\")\n",
    "print(\"=== Turn 2 ===\")\n",
    "print(r2.model_dump_json(indent=2))\n",
]

# Turn 3
CODE_TURN3 = [
    "# Turn 3 — long context; SummarizationMiddleware will compress if threshold is hit\n",
    "r3 = ask(\"Summarise everything discussed so far and convert 1000 GBP to JPY.\")\n",
    "print(\"=== Turn 3 (summarisation may trigger) ===\")\n",
    "print(r3.model_dump_json(indent=2))\n",
]

# Multi-session demo (Section 8)
CODE_MULTISESSION = [
    "session_a = {\"configurable\": {\"thread_id\": \"session-A\"}}\n",
    "session_b = {\"configurable\": {\"thread_id\": \"session-B\"}}\n",
    "\n",
    "# quick_ask reuses the same two-phase pipeline, just with different thread configs\n",
    "def quick_ask(query: str, cfg: dict) -> str:\n",
    "    return ask(query, cfg=cfg).summary\n",
    "\n",
    "\n",
    "print(\"Session A:\", quick_ask(\"Research AI in healthcare.\", session_a))\n",
    "print(\"Session B:\", quick_ask(\"Research blockchain in finance.\", session_b))\n",
    "\n",
    "# Session A continues — data_agent memory for session-A is unaffected by session-B\n",
    "print(\"Session A (cont.):\", quick_ask(\"Expand on my previous healthcare query.\", session_a))\n",
]

# ---------------------------------------------------------------------------
# Patch helpers
# ---------------------------------------------------------------------------

def make_code_cell(cell_id: str, source: list[str]) -> dict:
    return {
        "cell_type": "code",
        "execution_count": None,
        "id": cell_id,
        "metadata": {},
        "outputs": [],
        "source": source,
    }

def make_md_cell(cell_id: str, source: list[str]) -> dict:
    return {
        "cell_type": "markdown",
        "id": cell_id,
        "metadata": {},
        "source": source,
    }


def patch(nb: dict) -> dict:
    cells = nb["cells"]

    # Locate section-6 markdown by id
    target_ids = {
        "c3d4e5f6",   # Section 6 markdown
        "d3e4f5a6",   # agent init cell
        "e3f4a5b6",   # ask() + Turn 1
        "f3a4b5c6",   # Turn 2
        "a4b5c6d7",   # Turn 3
        "e4f5a6b7",   # multi-session demo (Section 8)
    }

    # Build index of cell positions
    idx = {c["id"]: i for i, c in enumerate(cells)}

    # Replace Section 6 markdown
    cells[idx["c3d4e5f6"]] = make_md_cell("c3d4e5f6", MD_S6)
    # Replace agent init
    cells[idx["d3e4f5a6"]] = make_code_cell("d3e4f5a6", CODE_INIT)
    # Replace ask() + Turn 1
    cells[idx["e3f4a5b6"]] = make_code_cell("e3f4a5b6", CODE_ASK)
    # Replace Turn 2
    cells[idx["f3a4b5c6"]] = make_code_cell("f3a4b5c6", CODE_TURN2)
    # Replace Turn 3
    cells[idx["a4b5c6d7"]] = make_code_cell("a4b5c6d7", CODE_TURN3)
    # Replace multi-session demo
    cells[idx["e4f5a6b7"]] = make_code_cell("e4f5a6b7", CODE_MULTISESSION)

    nb["cells"] = cells
    return nb


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    nb = json.loads(NB_PATH.read_text())
    nb = patch(nb)
    NB_PATH.write_text(json.dumps(nb, indent=1, ensure_ascii=False))
    print(f"✅  Patched {NB_PATH}")
    print("   Run the notebook from Section 6 onwards to verify.")
