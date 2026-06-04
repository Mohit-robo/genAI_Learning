#!/usr/bin/env python3
"""Generates resume_rag_pipeline.ipynb"""
import json
from pathlib import Path

OUT = Path(__file__).parent / "resume_rag_pipeline.ipynb"
PDF = "/home/silicon/projects/genAI_Learning/langraph/CreateOwnAgenticRAG/Mohit_Gaikwad _Ai_ML_Engineer.pdf"

def md(cell_id, text):
    return {"cell_type":"markdown","id":cell_id,"metadata":{},"source":[text]}

def code(cell_id, text):
    lines = text.split("\n")
    src = [l+"\n" for l in lines[:-1]] + [lines[-1]]
    return {"cell_type":"code","execution_count":None,"id":cell_id,"metadata":{},"outputs":[],"source":src}

cells = []

# ── TITLE ──────────────────────────────────────────────────────────────────
cells.append(md("aa01", """\
# Resume Intelligence — Agentic RAG Capstone

**What this notebook covers — one pipeline, zero redundancy:**

| Layer | Concept | Source |
|---|---|---|
| LLM Init | `init_chat_model`, single provider string | `langchain/pipeline.ipynb §1` |
| Messages | System / Human / AI / Tool types | `langchain/pipeline.ipynb §2` |
| Tools | `@tool` decorator, schema | `langchain/pipeline.ipynb §3` |
| Structured Output | Pydantic + `with_structured_output` | `langchain/pipeline.ipynb §5` |
| ReAct Loop | `tools_condition` + `ToolNode` | `langraph/3-Debugging/debugging.ipynb` |
| Multi-Agent | Supervisor → Researcher → Writer | `langraph/Agents/multiaiagent.ipynb` |
| Memory | `MemorySaver` + `thread_id` | `langraph/Agents/multiaiagent.ipynb` |
| Tracing | LangSmith environment tracing | `langraph/3-Debugging/debugging.ipynb` |
| RAG | PDF → Chunks → FAISS → Retriever | **This notebook** |

**Domain**: An agentic chatbot that answers questions about Mohit Gaikwad's resume.

---
```
User Query
    │
    ▼
┌────────────── LangGraph ReAct ──────────────┐
│  llm_node ──tool_call──► ToolNode           │
│     ▲                         │             │
│     └──── ToolMessage ────────┘             │
│     │                                       │
│     └── no tool call ──► END                │
└─────────────────────────────────────────────┘
    │ (parallel)
    ▼
┌──────────────────────────────────────────────┐
│  Multi-Agent Supervisor Graph                │
│  supervisor → researcher → writer → END      │
└──────────────────────────────────────────────┘
    │
    ▼
 CandidateProfile (Pydantic structured output)
```\
"""))

# ── SECTION 0: DEPS ────────────────────────────────────────────────────────
cells.append(md("aa02", """\
---
## 0 · Dependencies

Install once if not already present:
```bash
uv add sentence-transformers faiss-cpu pypdf
```
Or inside the notebook:
```python
import subprocess, sys
subprocess.run([sys.executable, "-m", "pip", "install", "sentence-transformers", "faiss-cpu", "pypdf"])
```\
"""))

# ── ENV SETUP ──────────────────────────────────────────────────────────────
cells.append(md("aa03", """\
---
## 1 · Environment Setup

Single cell — all keys + LangSmith tracing on. Pattern from `langchain/pipeline.ipynb §1` and `debugging.ipynb`.\
"""))

cells.append(code("aa04", """\
import os, re
from dotenv import load_dotenv

load_dotenv()

# Provider keys
os.environ["GROQ_API_KEY"]    = os.getenv("GROQ_API_KEY", "")
os.environ["OPENAI_API_KEY"]  = os.getenv("OPENAI_API_KEY", "")
os.environ["GOOGLE_API_KEY"]  = os.getenv("GOOGLE_API_KEY", "")

# LangSmith tracing — from debugging.ipynb
os.environ["LANGSMITH_TRACING"] = "true"
os.environ["LANGSMITH_PROJECT"] = "ResumeRAG"
os.environ["LANGSMITH_API_KEY"] = os.getenv("LANGCHAIN_API_KEY", "")

print("Keys loaded:", [k for k in ["GROQ_API_KEY","GOOGLE_API_KEY","LANGSMITH_API_KEY"] if os.environ.get(k)])
print("LangSmith tracing:", os.environ["LANGSMITH_TRACING"])\
"""))

# ── MODEL INIT ─────────────────────────────────────────────────────────────
cells.append(md("aa05", """\
---
## 2 · Model Initialisation

`init_chat_model` gives provider-agnostic initialisation — swap the model string to change providers with zero other changes.\
"""))

cells.append(code("aa06", """\
from langchain.chat_models import init_chat_model

# Change this one string to switch: "openai:gpt-4o" | "google_genai:gemini-2.0-flash"
MODEL_ID = "groq:qwen/qwen3-32b"
model = init_chat_model(MODEL_ID)
print("Model:", MODEL_ID)\
"""))

# ── PDF INGESTION ──────────────────────────────────────────────────────────
cells.append(md("aa07", """\
---
## 3 · PDF Ingestion & Chunking

Pipeline:  `PDF file → PyMuPDFLoader → raw Documents → RecursiveCharacterTextSplitter → chunks`

- **PyMuPDFLoader**: fast, preserves layout better than pypdf for resumes
- **RecursiveCharacterTextSplitter**: splits on `\\n\\n → \\n → " "` to keep semantic units together
- Chunk size 400 / overlap 60 keeps resume sections intact while staying within context windows\
"""))

cells.append(code("aa08", f"""\
from langchain_community.document_loaders import PyMuPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

PDF_PATH = "{PDF}"

# Load
loader = PyMuPDFLoader(PDF_PATH)
raw_docs = loader.load()
print(f"Pages loaded: {{len(raw_docs)}}")

# Split
splitter = RecursiveCharacterTextSplitter(
    chunk_size=400,
    chunk_overlap=60,
    separators=["\\n\\n", "\\n", " ", ""],
)
chunks = splitter.split_documents(raw_docs)
print(f"Chunks created: {{len(chunks)}}")
print("\\nSample chunk:\\n", chunks[0].page_content[:300])\
"""))

# ── EMBEDDINGS + FAISS ─────────────────────────────────────────────────────
cells.append(md("aa09", """\
---
## 4 · Embeddings & FAISS Vector Store

- **HuggingFaceEmbeddings** (`all-MiniLM-L6-v2`): 384-dim, runs locally, no API calls
- **FAISS**: in-memory exact search — GPU-accelerated if `faiss-gpu` is installed

After indexing, a `retriever` object exposes a `.invoke(query)` method that returns the top-k most relevant chunks.\
"""))

cells.append(code("aa10", """\
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

EMBED_MODEL = "all-MiniLM-L6-v2"

print(f"Loading embeddings model: {EMBED_MODEL}")
embeddings = HuggingFaceEmbeddings(model_name=EMBED_MODEL)

print("Building FAISS index...")
vectorstore = FAISS.from_documents(chunks, embeddings)

# Expose as retriever — top 4 chunks per query
retriever = vectorstore.as_retriever(search_kwargs={"k": 4})
print("Retriever ready.")\
"""))

cells.append(code("aa11", """\
# Smoke-test the retriever manually
test_query = "What machine learning skills does Mohit have?"
retrieved = retriever.invoke(test_query)
print(f"Retrieved {len(retrieved)} chunks for: '{test_query}'\\n")
for i, doc in enumerate(retrieved):
    print(f"── Chunk {i+1} ──")
    print(doc.page_content[:200])
    print()\
"""))

# ── TOOL LIBRARY ───────────────────────────────────────────────────────────
cells.append(md("aa12", """\
---
## 5 · Tool Library

All tools follow the `@tool` decorator pattern from `langchain/pipeline.ipynb §3`.

- **Type hints** + **docstrings** = the schema the LLM reads to decide when and how to call each tool
- Three tools cover the main resume query types: semantic retrieval, skills lookup, and experience summary
- The `clean_think` helper strips `<think>…</think>` blocks that Qwen3 emits in reasoning mode\
"""))

cells.append(code("aa13",
'from langchain_core.tools import tool\n'
'from langchain_core.messages import SystemMessage, HumanMessage, AIMessage, ToolMessage\n'
'\n'
'def clean_think(text: str) -> str:\n'
'    # Strip Qwen3 chain-of-thought tags from model output\n'
'    return re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()\n'
'\n'
'\n'
'@tool\n'
'def retrieve_from_resume(query: str) -> str:\n'
'    "Search Mohit Gaikwad resume for information relevant to the query.\\n'
'    Use for any question about skills, experience, projects, or education."\n'
'    docs = retriever.invoke(query)\n'
'    if not docs:\n'
'        return "No relevant information found in the resume."\n'
'    return "\\n\\n---\\n\\n".join(d.page_content for d in docs)\n'
'\n'
'\n'
'@tool\n'
'def get_skills_overview() -> str:\n'
'    "Return a concise overview of the technical skill areas of the candidate.\\n'
'    Use when asked about technologies or domains the candidate knows."\n'
'    docs = retriever.invoke("technical skills programming languages frameworks tools")\n'
'    context = " ".join(d.page_content for d in docs)\n'
'    resp = model.invoke([\n'
'        SystemMessage("Extract and list the technical skills from this resume excerpt. Be concise."),\n'
'        HumanMessage(context[:1500]),\n'
'    ])\n'
'    return clean_think(resp.content)\n'
'\n'
'\n'
'@tool\n'
'def get_experience_summary() -> str:\n'
'    "Return a timeline summary of the professional work experience of the candidate.\\n'
'    Use when asked about job history, roles, companies, or career progression."\n'
'    docs = retriever.invoke("work experience company role responsibilities")\n'
'    context = " ".join(d.page_content for d in docs)\n'
'    resp = model.invoke([\n'
'        SystemMessage("Summarise the work experience chronologically from this resume excerpt."),\n'
'        HumanMessage(context[:1500]),\n'
'    ])\n'
'    return clean_think(resp.content)\n'
'\n'
'\n'
'TOOLS = [retrieve_from_resume, get_skills_overview, get_experience_summary]\n'
'\n'
'# Inspect auto-generated schemas\n'
'for t in TOOLS:\n'
'    print(f"Tool: {t.name}")\n'
'    print(f"  Args: {t.args}")\n'
'    print()'
))

# ── STATE ──────────────────────────────────────────────────────────────────
cells.append(md("aa14", """\
---
## 6 · Agent State

`AgentState` extends `MessagesState` (the standard LangGraph message store) with two extra fields:

| Field | Purpose |
|---|---|
| `messages` | Full conversation history — `add_messages` reducer appends, never overwrites |
| `retrieved_context` | Latest RAG chunk(s) — passed between agents in the multi-agent graph |
| `final_answer` | Final synthesised answer — populated by the Writer agent |\
"""))

cells.append(code("aa15",
'from typing import Annotated, TypedDict\n'
'from langgraph.graph.message import add_messages\n'
'from langgraph.graph import MessagesState\n'
'\n'
'class AgentState(MessagesState):\n'
'    # Extended state for the Resume RAG pipeline\n'
'    retrieved_context: str = ""\n'
'    final_answer: str = ""\n'
'\n'
'print("AgentState fields:", list(AgentState.__annotations__.keys()))'
))

# ── REACT AGENT ────────────────────────────────────────────────────────────
cells.append(md("aa16", """\
---
## 7 · ReAct Agent — High-Level API (`create_react_agent`)

`create_react_agent` from `langgraph.prebuilt` builds the full ReAct loop automatically:

```
llm_node ──(tool_call?)──► ToolNode ──► llm_node (repeat)
                                │
                         no tool call
                                │
                               END
```

- **`MemorySaver`** checkpoints every state after each node — persisted per `thread_id`
- Each unique `thread_id` is a fully isolated conversation session
- The system prompt is the "persona" injected as a `SystemMessage` before every turn\
"""))

cells.append(code("aa17", """\
from langgraph.prebuilt import create_react_agent
from langgraph.checkpoint.memory import MemorySaver
from IPython.display import Image, display

SYSTEM_PROMPT = (
    "You are an expert HR analyst assistant. "
    "You have access to Mohit Gaikwad's resume via tools. "
    "Always retrieve relevant information before answering. "
    "Be factual, professional, and concise."
)

memory = MemorySaver()

react_agent = create_react_agent(
    model=model,
    tools=TOOLS,
    checkpointer=memory,
    prompt=SYSTEM_PROMPT,
)

# Visualise the compiled graph
try:
    display(Image(react_agent.get_graph().draw_mermaid_png()))
except Exception as e:
    print("Graph viz unavailable:", e)
    print(react_agent.get_graph().draw_mermaid())\
"""))

# ── CHATBOT ────────────────────────────────────────────────────────────────
cells.append(md("aa18", """\
---
## 8 · Multi-Turn Chatbot Demo

Three turns in the **same session** (`thread_id = "chat-resume-01"`):

- Turn 1 — broad skills question  
- Turn 2 — follow-up (memory carries context; no re-stating needed)  
- Turn 3 — specific project query

Each turn shows the tool calls made and the final synthesised answer.\
"""))

cells.append(code("aa19", """\
def chat(query: str, thread_id: str = "chat-resume-01") -> str:
    config = {"configurable": {"thread_id": thread_id}}
    response = react_agent.invoke(
        {"messages": [HumanMessage(content=query)]},
        config,
    )
    messages = response["messages"]
    # Collect tool calls made this turn
    tool_calls_made = [
        m.tool_calls for m in messages
        if hasattr(m, "tool_calls") and m.tool_calls
    ]
    if tool_calls_made:
        names = [c["name"] for calls in tool_calls_made for c in calls]
        print(f"  Tools called: {names}")
    final = clean_think(messages[-1].content)
    return final


print("=== Turn 1: Skills Overview ===")
r1 = chat("What are Mohit's core technical skills?")
print(r1[:600], "...\\n")

print("=== Turn 2: Follow-up (memory) ===")
r2 = chat("Which of those skills are most relevant for an MLOps role?")
print(r2[:600], "...\\n")

print("=== Turn 3: Specific Projects ===")
r3 = chat("Describe the most impactful AI/ML project he has worked on.")
print(r3[:600], "...")\
"""))

cells.append(code("aa20", """\
# Session isolation — Session B has zero knowledge of Session A
print("=== Session B (fresh, no prior context) ===")
r_b = chat("What is Mohit's educational background?", thread_id="chat-resume-02")
print(r_b[:500])\
"""))

# ── INSPECT STATE ──────────────────────────────────────────────────────────
cells.append(md("aa21", """\
---
## 9 · Inspecting Agent Memory State

`MemorySaver` stores a snapshot after every graph node.  
We can read the full conversation history for any thread at any time — useful for debugging.\
"""))

cells.append(code("aa22", """\
config = {"configurable": {"thread_id": "chat-resume-01"}}
snapshot = react_agent.get_state(config)

print(f"Messages in thread 'chat-resume-01': {len(snapshot.values['messages'])}")
for m in snapshot.values["messages"]:
    role = type(m).__name__
    content_preview = clean_think(str(m.content))[:100].replace("\\n"," ")
    print(f"  [{role}] {content_preview}")\
"""))

# ── MULTI-AGENT ────────────────────────────────────────────────────────────
cells.append(md("aa23", """\
---
## 10 · Multi-Agent Supervisor Graph

For complex queries that need distinct reasoning phases, we build a **Supervisor → Researcher → Writer** pipeline using a manual `StateGraph` — exposing the full LangGraph control flow.

```
START → supervisor
supervisor → researcher  (if no research_data yet)
supervisor → writer      (if research_data present, no final_answer)
supervisor → END         (if final_answer present)
researcher → supervisor  (always returns control)
writer     → supervisor  (always returns control)
```

**Why a separate graph?**  
`create_react_agent` is a black box — ideal for single-agent tasks.  
The manual graph makes every routing decision explicit and debuggable.\
"""))

cells.append(code("aa24", """\
from typing import Dict, Literal
from langgraph.graph import StateGraph, END, START
from langgraph.checkpoint.memory import MemorySaver

class SupervisorState(AgentState):
    next_agent: str = ""
    current_task: str = ""
    research_data: str = ""
    task_complete: bool = False


def _llm_decide(prompt: str) -> str:
    # Call LLM and strip reasoning tags
    resp = model.invoke([HumanMessage(prompt)])
    return clean_think(resp.content).strip().lower()


def supervisor_node(state: SupervisorState) -> Dict:
    msgs = state["messages"]
    task = state.get("current_task") or (msgs[-1].content if msgs else "")
    has_research = bool(state.get("research_data"))
    has_answer   = bool(state.get("final_answer"))

    decision = _llm_decide(
        f"You manage a research team (researcher, writer).\\n"
        f"Task: {task}\\n"
        f"Research done: {has_research} | Answer written: {has_answer}\\n"
        f"Respond with ONLY one word: researcher, writer, or done."
    )
    print(f"  [Supervisor] decision: '{decision}'")

    if "done" in decision or has_answer:
        next_a = "end"
        msg = "✅ Supervisor: Pipeline complete."
    elif "writer" in decision and has_research:
        next_a = "writer"
        msg = "📋 Supervisor → Writer"
    else:
        next_a = "researcher"
        msg = "📋 Supervisor → Researcher"

    return {"messages": [AIMessage(content=msg)], "next_agent": next_a, "current_task": task}


def researcher_node(state: SupervisorState) -> Dict:
    task = state.get("current_task", "")
    docs = retriever.invoke(task)
    research_data = "\\n\\n".join(d.page_content for d in docs)
    summary = _llm_decide(
        f"Summarise these resume excerpts for the task: {task}\\n\\n{research_data[:2000]}"
    )
    print(f"  [Researcher] gathered {len(docs)} chunks")
    return {
        "messages": [AIMessage(content=f"🔍 Researcher: Research complete.")],
        "research_data": research_data,
        "next_agent": "supervisor",
    }


def writer_node(state: SupervisorState) -> Dict:
    task     = state.get("current_task", "")
    research = state.get("research_data", "")[:2000]
    answer = _llm_decide(
        f"Write a professional, concise answer for:\\n{task}\\n\\nBased on:\\n{research}"
    )
    print(f"  [Writer] answer generated ({len(answer)} chars)")
    return {
        "messages": [AIMessage(content="✍️ Writer: Report complete.")],
        "final_answer": answer,
        "next_agent": "supervisor",
        "task_complete": True,
    }


def router(state: SupervisorState) -> Literal["supervisor","researcher","writer","__end__"]:
    next_a = state.get("next_agent", "supervisor")
    if next_a == "end" or state.get("task_complete", False):
        return END
    return next_a if next_a in ["supervisor","researcher","writer"] else "supervisor"


# Build graph
workflow = StateGraph(SupervisorState)
for name, fn in [("supervisor", supervisor_node), ("researcher", researcher_node), ("writer", writer_node)]:
    workflow.add_node(name, fn)

workflow.set_entry_point("supervisor")
for node in ["supervisor","researcher","writer"]:
    workflow.add_conditional_edges(node, router,
        {"supervisor":"supervisor","researcher":"researcher","writer":"writer", END:END})

multi_graph = workflow.compile(checkpointer=MemorySaver())
print("Multi-agent graph compiled.")\
"""))

cells.append(code("aa25", """\
try:
    display(Image(multi_graph.get_graph().draw_mermaid_png()))
except Exception:
    print(multi_graph.get_graph().draw_mermaid())\
"""))

cells.append(code("aa26", """\
multi_config = {"configurable": {"thread_id": "multi-agent-01"}}
result = multi_graph.invoke(
    {"messages": [HumanMessage("What are Mohit's key AI/ML projects and outcomes?")]},
    multi_config,
)
print("\\n=== Final Report ===")
print(result.get("final_answer", "No answer generated."))\
"""))

# ── STRUCTURED OUTPUT ──────────────────────────────────────────────────────
cells.append(md("aa27", """\
---
## 11 · Structured Output — `CandidateProfile`

Pattern from `langchain/pipeline.ipynb §5`:  
`model.with_structured_output(PydanticModel)` forces the model to emit a validated JSON object.

This is the **output boundary** — downstream systems (APIs, dashboards, databases) receive a typed object, not free text.\
"""))

cells.append(code("aa28",
'from pydantic import BaseModel, Field\n'
'from typing import List, Optional\n'
'\n'
'class CandidateProfile(BaseModel):\n'
'    # Structured profile extracted from resume\n'
'    name: str               = Field(description="Full name of the candidate")\n'
'    current_role: str       = Field(description="Most recent job title")\n'
'    years_of_experience: int= Field(description="Total years of professional experience")\n'
'    top_skills: List[str]   = Field(description="Top 6 technical skills")\n'
'    key_projects: List[str] = Field(description="Top 3 project names/descriptions")\n'
'    education: str          = Field(description="Highest degree and institution")\n'
'    career_summary: str     = Field(description="2-sentence executive summary")\n'
'    open_to_relocation: Optional[bool] = Field(None, description="Open to relocation if mentioned")\n'
'\n'
'profile_model = model.with_structured_output(CandidateProfile)\n'
'print("Schema fields:", list(CandidateProfile.model_fields.keys()))'
))

cells.append(code("aa29", """\
# Build context from FAISS
context_docs = retriever.invoke("name skills experience projects education")
context = "\\n\\n".join(d.page_content for d in context_docs)

profile: CandidateProfile = profile_model.invoke([
    SystemMessage(
        "Extract a structured candidate profile from the resume context. "
        "Only use information explicitly present in the text."
    ),
    HumanMessage(f"Resume context:\\n{context[:3000]}"),
])

print("=== Candidate Profile ===")
print(profile.model_dump_json(indent=2))\
"""))

cells.append(code("aa30", """\
# include_raw=True → inspect raw token usage AND parsed object
profile_model_raw = model.with_structured_output(CandidateProfile, include_raw=True)
raw_result = profile_model_raw.invoke([
    SystemMessage("Extract structured profile."),
    HumanMessage(f"Resume:\\n{context[:2000]}"),
])
print("Parsing error:", raw_result["parsing_error"])
print("Token usage:", raw_result["raw"].usage_metadata)
print("Name extracted:", raw_result["parsed"].name)\
"""))

# ── LANGSMITH DEBUGGING ────────────────────────────────────────────────────
cells.append(md("aa31", """\
---
## 12 · LangSmith Tracing & Debugging

Pattern from `langraph/3-Debugging/debugging.ipynb`:

- `LANGSMITH_TRACING=true` set in §1 automatically traces **every** LLM call and graph step
- The `run_id` is returned per-invoke and links directly to the LangSmith dashboard trace
- `step_callback` prints each node name as the graph executes — useful without the dashboard\
"""))

cells.append(code("aa32",
'from langchain_core.callbacks import BaseCallbackHandler\n'
'\n'
'class StepLogger(BaseCallbackHandler):\n'
'    # Prints each LangGraph node as it executes\n'
'    def on_chain_start(self, serialized, inputs, **kwargs):\n'
'        name = (serialized or {}).get("name", "unknown")\n'
'        if name not in {"RunnableSequence","RunnableLambda"}:\n'
'            print(f"  \u25b6 Node: {name}")\n'
'    def on_tool_start(self, serialized, input_str, **kwargs):\n'
'        print(f"    \u21b3 Tool: {(serialized or {}).get(chr(110)+chr(97)+chr(109)+chr(101),chr(63))} | input: {str(input_str)[:80]}")\n'
'\n'
'logger = StepLogger()\n'
'\n'
'print("=== Debug run with step logging ===")\n'
'debug_response = react_agent.invoke(\n'
'    {"messages": [HumanMessage("What is Mohit experience with deep learning?")]},\n'
'    {"configurable": {"thread_id": "debug-session-01"},\n'
'     "callbacks": [logger]},\n'
')\n'
'print("\\nFinal answer:")\n'
'print(clean_think(debug_response["messages"][-1].content)[:500])'
))

# ── SUMMARY ────────────────────────────────────────────────────────────────
cells.append(md("aa33", """\
---
## 13 · Architecture Summary

```
PDF Resume
    │ PyMuPDFLoader + RecursiveCharacterTextSplitter
    ▼
FAISS Vector Store (HuggingFace all-MiniLM-L6-v2)
    │ as_retriever(k=4)
    ▼
Tool Library (@tool × 3)
    │ retrieve_from_resume | get_skills_overview | get_experience_summary
    ▼
┌─────────────────────────────────────────────────────┐
│  ReAct Agent (create_react_agent)                   │
│  model: init_chat_model("groq:qwen/qwen3-32b")      │
│  checkpointer: MemorySaver (thread_id isolation)    │
└─────────────────────────────────────────────────────┘
    │ parallel path
    ▼
┌─────────────────────────────────────────────────────┐
│  Multi-Agent Supervisor Graph (StateGraph)          │
│  supervisor → researcher → writer → END             │
│  checkpointer: MemorySaver                          │
└─────────────────────────────────────────────────────┘
    │
    ▼
CandidateProfile (Pydantic) — structured output boundary

All runs traced in LangSmith (LANGSMITH_TRACING=true)
```

**Key design decisions:**
- One `MODEL_ID` string controls the LLM provider everywhere
- `MemorySaver` + `thread_id` gives isolated multi-session memory for free
- `@tool` docstrings are the schema — keep them precise
- `clean_think()` makes Qwen3 reasoning mode safe for all parsers
- Structured output is a **separate model call** — never mix tool-calling + `response_format` (Groq limitation)\
"""))

# ── WRITE NOTEBOOK ─────────────────────────────────────────────────────────
nb = {
    "cells": cells,
    "metadata": {
        "kernelspec": {"display_name": ".venv", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.11.15"},
    },
    "nbformat": 4,
    "nbformat_minor": 5,
}

OUT.write_text(json.dumps(nb, indent=1, ensure_ascii=False))
print(f"✅ Notebook written: {OUT}")
print(f"   Cells: {len(cells)}")
