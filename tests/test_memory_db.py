import tempfile
import unittest
from pathlib import Path

from app.agents.graph import start_round, submit_answer
from app.memory.db import (
    delete_session,
    get_session_record,
    list_sessions,
    load_latest_session,
    load_session,
    save_session,
)
from app.schemas.data_models import Difficulty, RoleCode, Topic
from app.schemas.interview_state import InterviewState, SessionStatus


class MemoryDbTests(unittest.TestCase):
    def test_session_can_resume_after_restart(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = Path(tmpdir) / "memory.sqlite3"
            state = InterviewState(
                user_id="user-1",
                role=RoleCode.MLE,
                max_rounds=2,
                difficulty=Difficulty.MEDIUM,
                topic=Topic.RAG,
                flags={"mock_llm": True, "fixed_topic": True},
            )

            save_session(state, db_path=db_path)
            in_progress = start_round(state)
            save_session(in_progress, db_path=db_path)

            resumed = load_session(in_progress.session_id, db_path=db_path)
            self.assertEqual(resumed.session_id, in_progress.session_id)
            self.assertEqual(resumed.question, in_progress.question)
            self.assertTrue(resumed.flags["awaiting_answer"])
            self.assertEqual(resumed.current_round, 0)

            resumed = submit_answer(
                resumed,
                "I would define requirements, explain retrieval and generation tradeoffs, and cover evaluation.",
            )
            save_session(resumed, db_path=db_path)

            latest = load_latest_session(user_id="user-1", db_path=db_path)
            self.assertEqual(latest.current_round, 1)
            self.assertEqual(len(latest.history), 1)
            self.assertIn("rag", latest.skill_signals)

            latest = start_round(latest)
            latest = submit_answer(
                latest,
                "I would discuss chunking, ranking, latency, and production failure modes.",
            )
            save_session(latest, db_path=db_path)

            reloaded = load_session(latest.session_id, db_path=db_path)
            self.assertEqual(reloaded.session_status, SessionStatus.COMPLETED)
            self.assertEqual(len(reloaded.history), 2)
            self.assertEqual(reloaded.history[0].round, 1)
            self.assertEqual(reloaded.history[1].round, 2)

    def test_list_and_delete_session(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = Path(tmpdir) / "memory.sqlite3"
            state = InterviewState(
                user_id="user-2",
                role=RoleCode.GENAI,
                max_rounds=1,
                difficulty=Difficulty.EASY,
                flags={"mock_llm": True},
            )

            save_session(state, db_path=db_path)
            sessions = list_sessions(user_id="user-2", db_path=db_path)
            self.assertEqual(len(sessions), 1)
            self.assertEqual(sessions[0]["session_id"], state.session_id)

            record = get_session_record(state.session_id, db_path=db_path)
            self.assertEqual(record["role"], RoleCode.GENAI.value)
            self.assertEqual(record["current_round"], 0)

            delete_session(state.session_id, db_path=db_path)
            self.assertEqual(list_sessions(user_id="user-2", db_path=db_path), [])


if __name__ == "__main__":
    unittest.main()
