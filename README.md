# ai-agent

A step-by-step tool-using AI agent built with LangChain and LangGraph.

| Step | File | What it covers |
|---|---|---|
| 1 | `step1_chat.py` | Calling a chat model: `invoke`, message lists, streaming |
| 2 | `step2_tools.py` | Defining tools with `@tool`, `bind_tools`, running one tool-call round by hand |
| 3 | `step3_graph.py` | The agent loop as a LangGraph `StateGraph`: state, nodes, conditional edges, `ToolNode` |
| 4 | `step4_memory.py` | Multi-turn chat with a checkpointer and `thread_id`, token streaming |

Shared code lives in `agent/`: `common.py` creates the model, `tools.py` defines the tools (calculator, current time, note search).

## Setup

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
cp .env.example .env   # then add your ANTHROPIC_API_KEY
```

## Run

```bash
.venv/bin/python step1_chat.py
.venv/bin/python step2_tools.py
.venv/bin/python step3_graph.py
.venv/bin/python step4_memory.py   # interactive: /new, /state, /quit
```
