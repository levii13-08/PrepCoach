"""FastAPI surface for PrepCoach Phase 11."""

from __future__ import annotations

from typing import Optional

from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel

from app.memory.db import list_sessions
from app.schemas.interview_state import InterviewState
from app.services.interview_service import (
    AnswerInterviewRequest,
    StartInterviewRequest,
    answer_interview,
    begin_interview,
    get_latest_session,
    get_session,
)


class HealthResponse(BaseModel):
    status: str


app = FastAPI(
    title="PrepCoach API",
    version="0.1.0",
    description="API for running and reviewing PrepCoach interview sessions.",
)


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    return HealthResponse(status="ok")


@app.post("/interviews/start", response_model=InterviewState)
def start_interview(request: StartInterviewRequest) -> InterviewState:
    try:
        return begin_interview(request)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Failed to start interview: {exc}") from exc


@app.post("/interviews/{session_id}/answer", response_model=InterviewState)
def submit_answer(session_id: str, request: AnswerInterviewRequest) -> InterviewState:
    try:
        return answer_interview(session_id, request)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Failed to answer interview: {exc}") from exc


@app.get("/interviews/{session_id}", response_model=InterviewState)
def fetch_session(
    session_id: str,
    db_path: Optional[str] = Query(default=None),
) -> InterviewState:
    try:
        return get_session(session_id, db_path=db_path)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.get("/interviews/latest", response_model=InterviewState)
def fetch_latest_session(
    user_id: Optional[str] = Query(default=None),
    db_path: Optional[str] = Query(default=None),
) -> InterviewState:
    try:
        return get_latest_session(user_id=user_id, db_path=db_path)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.get("/interviews")
def fetch_sessions(
    user_id: Optional[str] = Query(default=None),
    db_path: Optional[str] = Query(default=None),
) -> list[dict]:
    return list_sessions(user_id=user_id, db_path=db_path)

