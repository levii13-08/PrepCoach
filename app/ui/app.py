"""Streamlit UI for PrepCoach Phase 11."""

from __future__ import annotations

import sys
from concurrent.futures import Future, ThreadPoolExecutor
from uuid import uuid4
from pathlib import Path

import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.config import PUBLIC_DEMO
from app.agents.graph import search_demo_references
from app.llm.groq_llm import has_valid_groq_key
from app.ui.demo_index import restore_demo_index
from app.schemas.data_models import Difficulty, RoleCode, Topic
from app.schemas.interview_state import InterviewState, SessionStatus
from app.services.interview_service import (
    AnswerInterviewRequest,
    StartInterviewRequest,
    answer_interview,
    begin_interview,
)

st.set_page_config(page_title="PrepCoach", page_icon="PC", layout="wide")


def _init_state() -> None:
    st.session_state.setdefault("interview_state", None)
    st.session_state.setdefault("error_message", None)
    if PUBLIC_DEMO and "owner_id" not in st.session_state:
        st.session_state["owner_id"] = uuid4().hex


@st.cache_resource
def _prepare_demo() -> Future:
    restore_demo_index()
    # Run a corpus-only search while the visitor chooses interview settings.
    pool = ThreadPoolExecutor(max_workers=1)
    warmup = pool.submit(search_demo_references, "Machine Learning Engineer ml medium interview question")
    pool.shutdown(wait=False)
    return warmup


def _start_interview() -> None:
    topic_value = st.session_state.get("topic_value")
    request = StartInterviewRequest(
        role=RoleCode(st.session_state["role_value"]),
        user_id=(st.session_state["owner_id"] if PUBLIC_DEMO else st.session_state.get("user_id") or None),
        max_rounds=st.session_state["rounds_value"],
        difficulty=Difficulty(st.session_state["difficulty_value"]),
        topic=Topic(topic_value) if topic_value != "auto" else None,
        dataset=st.session_state["dataset_value"],
        mock_llm=st.session_state["mock_value"],
    )
    try:
        if PUBLIC_DEMO and not request.mock_llm and not _prepare_demo().done():
            st.info("Loading the interview models for the first visitor. Your question will appear automatically.")
        with st.spinner("Preparing your first question…"):
            st.session_state["interview_state"] = begin_interview(request)
    except Exception:
        st.session_state["error_message"] = "Could not start the interview. Please try again."
        return
    st.session_state["error_message"] = None


def _submit_answer() -> None:
    current_state: InterviewState = st.session_state["interview_state"]
    answer = st.session_state.get("answer_value", "").strip()
    if not answer:
        st.session_state["error_message"] = "Please enter an answer before submitting."
        return
    if PUBLIC_DEMO and len(answer) > 2000:
        st.session_state["error_message"] = "Please limit your answer to 2,000 characters."
        return
    try:
        next_state = answer_interview(
            current_state.session_id,
            AnswerInterviewRequest(
                answer=answer,
                dataset=st.session_state["dataset_value"],
            ),
        )
    except Exception:
        st.session_state["error_message"] = "Could not save your answer. Please try again."
        return
    st.session_state["interview_state"] = next_state
    st.session_state["answer_value"] = ""
    st.session_state["error_message"] = None


def _render_sidebar() -> None:
    with st.sidebar:
        st.title("PrepCoach")
        st.caption("AI interview practice and coaching")
        st.selectbox("Role", [role.value for role in RoleCode], key="role_value")
        st.selectbox("Difficulty", [difficulty.value for difficulty in Difficulty], key="difficulty_value")
        st.selectbox("Topic", ["auto"] + [topic.value for topic in Topic], key="topic_value")
        st.session_state["dataset_value"] = "demo"
        st.caption("Dataset: curated demo profile")
        live_available = has_valid_groq_key()
        st.toggle("Mock LLM", value=not PUBLIC_DEMO or not live_available, key="mock_value",
                  disabled=PUBLIC_DEMO and not live_available)
        st.number_input("Rounds", min_value=1, max_value=3 if PUBLIC_DEMO else 10,
                        value=3, step=1, key="rounds_value")
        if PUBLIC_DEMO:
            st.caption("Interview history is temporary. Avoid entering personal information.")
        else:
            st.text_input("User ID", key="user_id")
        st.button("Start Interview", use_container_width=True, on_click=_start_interview)


def _render_interview(state: InterviewState) -> None:
    if PUBLIC_DEMO:
        if state.flags.get("mock_llm"):
            st.info("This session started in mock mode. Start a new interview with Mock LLM off to use Groq.")
        else:
            for flag, label in (
                ("generation_error", "The current question uses a template."),
                ("evaluation_error", "The latest score uses the local rubric."),
                ("retrieval_error", "The current round may lack reference material."),
            ):
                if reason := state.flags.get(flag):
                    st.warning(f"{label} {reason}")
    st.subheader("Interview Session")
    metrics = st.columns(4)
    metrics[0].metric("Session", state.session_id[:8])
    metrics[1].metric("Round", f"{state.current_round}/{state.max_rounds}")
    metrics[2].metric("Difficulty", state.difficulty.value)
    metrics[3].metric("Status", state.session_status.value)

    if state.question and state.session_status == SessionStatus.ACTIVE:
        st.markdown("### Current Question")
        st.write(state.question)
        st.text_area("Your answer", key="answer_value", height=180)
        st.button("Submit Answer", type="primary", on_click=_submit_answer)

    if state.scores is not None:
        st.markdown("### Latest Feedback")
        st.write(f"Score: {state.scores.total}/10")
        st.write(state.scores.feedback)

    if state.history:
        st.markdown("### History")
        for record in reversed(state.history):
            label = f"Round {record.round} - {record.topic or record.round_type.value} - {record.scores.total}/10"
            with st.expander(label):
                st.write(record.question)
                st.write(record.user_answer)
                st.write(record.scores.feedback)

    if state.learning_roadmap:
        st.markdown("### Coaching Roadmap")
        roadmap = state.learning_roadmap
        st.write(roadmap.get("summary", ""))
        for item in roadmap.get("items", []):
            st.markdown(f"**{item['priority']}. {item['skill']}**")
            st.write(item["goal"])
            st.caption(item.get("why_this_matters", ""))
            for task in item.get("practice_tasks", [])[:3]:
                st.write(f"- {task}")


def main() -> None:
    if PUBLIC_DEMO:
        try:
            _prepare_demo()
        except Exception:
            st.error("The interview corpus is temporarily unavailable.")
            return
    _init_state()
    _render_sidebar()

    st.title("PrepCoach Interview Studio")
    st.caption("Run real or mock interview sessions, then inspect feedback and coaching in one place.")

    if st.session_state.get("error_message"):
        st.error(st.session_state["error_message"])

    state = st.session_state.get("interview_state")
    if state is None:
        st.info("Start an interview from the sidebar to generate the first question.")
        return

    try:
        _render_interview(state)
    except Exception as exc:
        if PUBLIC_DEMO:
            st.error("Could not display the interview.")
        else:
            st.exception(exc)


main()
