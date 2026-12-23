from __future__ import annotations

from pydantic import BaseModel, Field


class UploadResponse(BaseModel):
    session_id: str
    filename: str
    n_rows: int
    n_columns: int
    columns: list[str]


class AnalyzeRequest(BaseModel):
    session_id: str
    objective: str = Field(
        default="Perform a general exploratory analysis and surface data quality issues and key insights.",
        description="What the user wants DataPilot to focus on, e.g. "
        "'find data quality issues before we train a model' or "
        "'explain what drives revenue in this dataset'.",
    )


class ToolCallLog(BaseModel):
    tool: str
    args: dict


class AnalyzeResponse(BaseModel):
    session_id: str
    report_markdown: str
    tool_calls: list[ToolCallLog]
    iterations: int


class ChatRequest(BaseModel):
    session_id: str
    message: str


class ChatResponse(BaseModel):
    session_id: str
    reply_markdown: str
    tool_calls: list[ToolCallLog]
