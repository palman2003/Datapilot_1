"""
DataPilot API.

Endpoints:
  POST /upload    -- upload a dataset (csv/xlsx/json/parquet), get a session_id back
  POST /analyze   -- run the autonomous agent against a session's dataset for
                      a stated objective, get back a markdown report + tool-call trace
  POST /chat      -- ask a follow-up question in the same session; the agent
                      keeps using tools as needed and remembers prior turns
  GET  /session/{session_id}/preview -- quick peek at the loaded dataset
  GET  /session/{session_id}/summary|missing|duplicates|stats|outliers|correlations
       -- deterministic, non-LLM chart-data endpoints (call the tool functions
          directly) so a frontend can render charts instantly without waiting
          on / parsing the agent's tool-call trace
  GET  /session/{session_id}/distribution/{column}
  GET  /health
"""
from __future__ import annotations

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from app.agent.graph import datapilot_graph
from app.agent import tools as t
from app.config import settings
from app.models.schemas import (
    AnalyzeRequest,
    AnalyzeResponse,
    ChatRequest,
    ChatResponse,
    ToolCallLog,
    UploadResponse,
)
from app.services.data_loader import load_dataframe
from app.services.session_store import session_store
from app.utils.serialization import to_jsonable

app = FastAPI(
    title="DataPilot",
    description="Agentic AI Data Scientist -- autonomous dataset profiling, "
    "quality checks, and insight generation via tool-based LLM reasoning.",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "env": settings.APP_ENV, "model": settings.QWEN_MODEL}


@app.post("/upload", response_model=UploadResponse)
async def upload(file: UploadFile = File(...)) -> UploadResponse:
    raw = await file.read()
    size_mb = len(raw) / (1024 * 1024)
    if size_mb > settings.MAX_UPLOAD_MB:
        raise HTTPException(413, f"File exceeds {settings.MAX_UPLOAD_MB}MB limit")

    try:
        df = load_dataframe(file.filename, raw)
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(400, f"Could not parse file: {exc}") from exc

    if df.empty:
        raise HTTPException(400, "Uploaded dataset is empty")

    session = session_store.create(filename=file.filename, df=df)
    return UploadResponse(
        session_id=session.session_id,
        filename=session.filename,
        n_rows=df.shape[0],
        n_columns=df.shape[1],
        columns=list(df.columns),
    )


@app.get("/session/{session_id}/preview")
def preview(session_id: str, n: int = 10) -> dict:
    try:
        session = session_store.require(session_id)
    except KeyError as exc:
        raise HTTPException(404, str(exc)) from exc
    return to_jsonable({"columns": list(session.df.columns), "rows": session.df.head(n)})


def _ensure_session(session_id: str) -> None:
    """Raise a 404 early with a clean message if the session doesn't exist."""
    try:
        session_store.require(session_id)
    except KeyError as exc:
        raise HTTPException(404, str(exc)) from exc


@app.get("/session/{session_id}/summary")
def summary(session_id: str) -> dict:
    _ensure_session(session_id)
    return t.profile_dataset.invoke({"session_id": session_id})


@app.get("/session/{session_id}/missing")
def missing(session_id: str) -> dict:
    _ensure_session(session_id)
    return t.detect_missing_values.invoke({"session_id": session_id})


@app.get("/session/{session_id}/duplicates")
def duplicates(session_id: str) -> dict:
    _ensure_session(session_id)
    return t.detect_duplicates.invoke({"session_id": session_id})


@app.get("/session/{session_id}/stats")
def stats(session_id: str) -> dict:
    _ensure_session(session_id)
    return t.compute_statistics.invoke({"session_id": session_id, "columns": None})


@app.get("/session/{session_id}/outliers")
def outliers(session_id: str) -> dict:
    _ensure_session(session_id)
    return t.detect_outliers.invoke({"session_id": session_id, "columns": None})


@app.get("/session/{session_id}/correlations")
def correlations(session_id: str) -> dict:
    _ensure_session(session_id)
    return t.compute_correlations.invoke({"session_id": session_id})


@app.get("/session/{session_id}/distribution/{column}")
def distribution(session_id: str, column: str) -> dict:
    _ensure_session(session_id)
    return t.analyze_column_distribution.invoke({"session_id": session_id, "column": column})


def _extract_tool_calls(messages: list) -> list[ToolCallLog]:
    calls: list[ToolCallLog] = []
    for m in messages:
        if isinstance(m, AIMessage) and getattr(m, "tool_calls", None):
            for tc in m.tool_calls:
                calls.append(ToolCallLog(tool=tc["name"], args=tc.get("args", {})))
    return calls


@app.post("/analyze", response_model=AnalyzeResponse)
def analyze(req: AnalyzeRequest) -> AnalyzeResponse:
    try:
        session = session_store.require(req.session_id)
    except KeyError as exc:
        raise HTTPException(404, str(exc)) from exc

    initial_messages = [HumanMessage(content=f"Analysis objective: {req.objective}")]
    result = datapilot_graph.invoke(
        {"messages": initial_messages, "session_id": req.session_id, "iterations": 0},
        config={"recursion_limit": 50},
    )

    session.messages = result["messages"]  # persist conversation for follow-up /chat calls
    final_message = result["messages"][-1]

    return AnalyzeResponse(
        session_id=req.session_id,
        report_markdown=final_message.content,
        tool_calls=_extract_tool_calls(result["messages"]),
        iterations=result.get("iterations", 0),
    )


@app.post("/chat", response_model=ChatResponse)
def chat(req: ChatRequest) -> ChatResponse:
    try:
        session = session_store.require(req.session_id)
    except KeyError as exc:
        raise HTTPException(404, str(exc)) from exc

    messages = [*session.messages, HumanMessage(content=req.message)]
    result = datapilot_graph.invoke(
        {"messages": messages, "session_id": req.session_id, "iterations": 0},
        config={"recursion_limit": 50},
    )

    session.messages = result["messages"]
    final_message = result["messages"][-1]
    new_tool_calls = _extract_tool_calls(result["messages"][len(messages) :])

    return ChatResponse(
        session_id=req.session_id,
        reply_markdown=final_message.content,
        tool_calls=new_tool_calls,
    )
