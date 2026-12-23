"""
Very small in-memory session registry.

For a production deployment you'd swap this for Redis / a database,
but for a single-process prototype/demo this keeps things simple:
each uploaded dataset gets a session_id, and the DataFrame + running
conversation for that session live here for the process lifetime.
"""
from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from typing import Any

import pandas as pd


@dataclass
class Session:
    session_id: str
    filename: str
    df: pd.DataFrame
    messages: list[Any] = field(default_factory=list)  # LangChain BaseMessage objects


class SessionStore:
    def __init__(self) -> None:
        self._sessions: dict[str, Session] = {}

    def create(self, filename: str, df: pd.DataFrame) -> Session:
        session_id = str(uuid.uuid4())
        session = Session(session_id=session_id, filename=filename, df=df)
        self._sessions[session_id] = session
        return session

    def get(self, session_id: str) -> Session | None:
        return self._sessions.get(session_id)

    def require(self, session_id: str) -> Session:
        session = self.get(session_id)
        if session is None:
            raise KeyError(f"No session found for id '{session_id}'")
        return session

    def delete(self, session_id: str) -> None:
        self._sessions.pop(session_id, None)


# Single process-wide instance used across the app.
session_store = SessionStore()
