<<<<<<< HEAD
# DataPilot -- Agentic AI Data Scientist

DataPilot is an autonomous AI Data Scientist. You upload a dataset and tell
it what you're trying to understand; it profiles the data, runs the quality
checks and statistical analyses it decides are relevant, and comes back with
a written report of findings and recommendations -- the same way a human
analyst would poke around a new dataset before writing up results.

The "agentic" part: DataPilot doesn't run a fixed pipeline. A Qwen LLM
reasons over the dataset's shape and the user's objective, decides which
tool to call next (profile it? check missing values? look for outliers in a
specific column? compute correlations?), reads the result, and decides what
to do next -- looping until it has enough to write a final report.

## Architecture

```
                     ┌─────────────────────────────────────────┐
                     │                FastAPI                  │
                     │  POST /upload   POST /analyze  /chat     │
                     └───────────────────┬───────────────────--┘
                                          │
                                          ▼
                     ┌─────────────────────────────────────────┐
                     │           LangGraph agent loop           │
                     │                                          │
                     │   ┌────────┐  tool_calls?   ┌─────────┐  │
                     │   │ agent  │ ─────────────► │  tools  │  │
                     │   │ (Qwen) │ ◄───────────── │ (exec)  │  │
                     │   └────────┘   ToolMessage   └─────────┘ │
                     │        │                                 │
                     │        │ no more tool_calls               │
                     │        ▼                                 │
                     │   final report (markdown)                │
                     └─────────────────────────────────────────┘
                                          │
                                          ▼
                     ┌─────────────────────────────────────────┐
                     │     Tool layer (app/agent/tools.py)      │
                     │  profile_dataset · detect_missing_values │
                     │  detect_duplicates · compute_statistics  │
                     │  detect_outliers · compute_correlations  │
                     │  analyze_column_distribution             │
                     └─────────────────────────────────────────┘
                                          │
                                          ▼
                     ┌─────────────────────────────────────────┐
                     │   In-memory session store (pandas df)    │
                     └─────────────────────────────────────────┘
```

**Why LangGraph instead of a manual while-loop:** the agent/tools node
structure with conditional edges is exactly the "reason -> act -> observe"
cycle an agent needs, and LangGraph gives you that graph, message-history
management, and a recursion/iteration cap for free, instead of hand-rolling
a loop around `chat.completions.create`.

**Why tool-based reasoning:** rather than always running every analysis
(slow, noisy, and often irrelevant), the LLM is given a menu of tools with
docstrings describing what each does and when to use it, and it picks a
relevant subset based on the data it's already seen and the user's stated
objective. A dataset with no numeric columns won't get an outlier or
correlation pass; a dataset with heavy missingness will get more attention
paid to which columns are affected and why that might matter.

## Project layout

```
datapilot/
├── app/
│   ├── main.py              # FastAPI app: /upload, /analyze, /chat
│   ├── config.py            # env-driven settings (pydantic-settings)
│   ├── llm.py                # Qwen client factory (DashScope / HF, OpenAI-compatible)
│   ├── agent/
│   │   ├── graph.py          # LangGraph StateGraph: agent <-> tools loop
│   │   ├── state.py          # AgentState TypedDict
│   │   ├── tools.py          # the 7 data-analysis tools exposed to the LLM
│   │   └── prompts.py        # system prompt driving the agent's behavior
│   ├── services/
│   │   ├── data_loader.py    # csv/xlsx/json/parquet -> pandas.DataFrame
│   │   └── session_store.py  # in-memory session_id -> DataFrame + history
│   ├── models/schemas.py     # pydantic request/response models
│   └── utils/serialization.py# numpy/pandas -> JSON-safe conversion
├── sample_data/sales_sample.csv
├── tests/test_tools.py
├── requirements.txt
└── .env.example
```

## Setup

```bash
python -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt

cp .env.example .env
# edit .env and set QWEN_API_KEY (DashScope) -- see below
```

### Getting a Qwen API key (DashScope, default)

1. Create an account at https://dashscope.console.aliyun.com/
2. Generate an API key and set `QWEN_API_KEY` in `.env`.
3. `QWEN_MODEL` defaults to `qwen-plus`; `qwen-max` or `qwen-turbo` also work
   (tool calling is supported on all three).

### Using Hugging Face Inference Endpoints instead

Set in `.env`:
```
QWEN_PROVIDER=huggingface
HF_API_KEY=your_hf_token
HF_MODEL=Qwen/Qwen2.5-72B-Instruct
```
Note: tool-calling support on HF Inference Endpoints depends on the
deployment; a dedicated endpoint running an Instruct model with function
calling enabled is recommended over the free shared inference API.

## Running it

```bash
uvicorn app.main:app --reload --port 8000
```

Interactive API docs: http://localhost:8000/docs

## Usage

**1. Upload a dataset**
```bash
curl -F "file=@sample_data/sales_sample.csv" http://localhost:8000/upload
# => {"session_id": "...", "filename": "sales_sample.csv", "n_rows": 15, ...}
```

**2. Run the autonomous analysis**
```bash
curl -X POST http://localhost:8000/analyze \
  -H "Content-Type: application/json" \
  -d '{
        "session_id": "<session_id from step 1>",
        "objective": "Check data quality before we use this for a revenue model, and tell me what stands out."
      }'
```
Returns a markdown report plus a `tool_calls` trace showing exactly which
tools the agent chose to call and with what arguments -- useful for
demoing/debugging the agentic reasoning.

**3. Ask follow-up questions in the same session**
```bash
curl -X POST http://localhost:8000/chat \
  -H "Content-Type: application/json" \
  -d '{"session_id": "<session_id>", "message": "Which region has the worst missing-value problem?"}'
```
The agent remembers the prior conversation and can call more tools if it
needs fresh evidence to answer.

## Running tests

The tool layer is tested directly (no LLM calls needed, runs offline):
```bash
pytest tests/ -v
```

## Extending it

- **Add a new analysis capability:** write a new `@tool`-decorated function
  in `app/agent/tools.py` with a clear docstring (the LLM reads it to decide
  when to call it) and add it to `ALL_TOOLS`. No other wiring needed.
- **Swap the LLM provider:** `app/llm.py` is the only place that constructs
  the model client -- point it at any OpenAI-compatible endpoint.
- **Persist sessions across restarts:** replace `SessionStore` in
  `app/services/session_store.py` with a Redis- or DB-backed implementation;
  the rest of the app only depends on its `create/get/require` interface.
- **Add charts:** a `generate_chart` tool that returns a base64 PNG (e.g.
  via matplotlib) slots in the same way as the existing tools.

## Tech stack

Python · LangGraph · FastAPI · Qwen (via DashScope / HF, OpenAI-compatible
tool calling) · pandas · pydantic
=======
# datapilot
Data processing and visualizing agent
>>>>>>> a303343aa5632560f5d52bd0c64f1febc39d17d3
