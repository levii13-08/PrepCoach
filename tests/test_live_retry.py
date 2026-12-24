import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from app.llm.demo_quota import DemoQuotaExceeded
from app.memory.db import load_session, save_session
from app.schemas.data_models import RoleCode
from app.schemas.evaluation import EvaluationScore
from app.schemas.interview_state import InterviewState, SessionStatus
from app.services.interview_service import AnswerInterviewRequest, answer_interview, retry_question


class LiveRetryTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.db = str(Path(folder.name) / "sessions.sqlite3")
        self.state = InterviewState(
            role=RoleCode.MLE, max_rounds=3, question="Explain overfitting.",
            flags={"mock_llm": False, "awaiting_answer": True},
        )
        save_session(self.state, db_path=self.db)
        self.request = AnswerInterviewRequest(answer="Check the validation gap.", db_path=self.db)
        self.score = EvaluationScore(correctness=8, completeness=8, clarity=8, alignment=8,
                                     total=8, feedback="Good description of validation.")

    @patch("app.services.interview_service.find_matching_job", return_value=None)
    @patch("app.agents.graph.retrieve", return_value=[])
    @patch("app.agents.graph.generate_question_set")
    @patch("app.agents.graph.evaluate_answer")
    def test_three_live_rounds_with_independent_retries(self, evaluate, generate, retrieve, job):
        blocked = DemoQuotaExceeded("Busy", 12345)
        evaluate.side_effect = [self.score, blocked, self.score, blocked, self.score]
        question = SimpleNamespace(question="How would you validate the model?", expected_points=["split"],
                                   source="docs")
        result = SimpleNamespace(questions=[question], retrieval_warning=None)
        generate.side_effect = [result, blocked, result]
        session = self.state.session_id
        answer_interview(session, self.request)
        paused = answer_interview(session, self.request)
        self.assertEqual(paused.current_round, 1)
        self.assertEqual(len(paused.history), 1)
        self.assertEqual(paused.flags["evaluation_retry_at"], 12345)
        self.assertEqual(load_session(session, db_path=self.db).user_answer, self.request.answer)
        self.assertEqual(generate.call_count, 1)

        waiting = answer_interview(session, self.request)
        self.assertEqual(waiting.current_round, 2)
        self.assertIsNone(waiting.question)
        self.assertEqual(waiting.flags["generation_retry_at"], 12345)
        ready = retry_question(session, self.db)
        self.assertEqual(ready.question, question.question)
        self.assertEqual(evaluate.call_count, 3)
        self.assertEqual(retrieve.call_count, 2)

        final_wait = answer_interview(session, self.request)
        self.assertEqual(final_wait.session_status, SessionStatus.ACTIVE)
        complete = answer_interview(session, self.request)
        self.assertEqual(complete.session_status, SessionStatus.COMPLETED)
        self.assertEqual([r.round for r in complete.history], [1, 2, 3])
        self.assertTrue(all(r.scores == self.score for r in complete.history))

    @patch("app.agents.graph.evaluate_answer", side_effect=TimeoutError())
    def test_timeout_preserves_unscored_round(self, evaluate):
        paused = answer_interview(self.state.session_id, self.request)
        self.assertIn("evaluation_error", paused.flags)
        self.assertIsNone(paused.scores)
        self.assertFalse(paused.history)
        self.assertFalse(paused.skill_signals)
