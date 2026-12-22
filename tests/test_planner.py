import unittest

from app.agents.planner import plan_next_round
from app.schemas.data_models import Difficulty, RoleCode, Topic
from app.schemas.evaluation import EvaluationScore
from app.schemas.interview_state import InterviewState, RoundRecord, RoundType


def _round(topic: Topic, total: float) -> RoundRecord:
    return RoundRecord(
        round=1,
        round_type=RoundType.ML,
        topic=topic.value,
        difficulty=Difficulty.MEDIUM,
        question="Question?",
        user_answer="Answer",
        expected_points=["point"],
        scores=EvaluationScore(
            correctness=total,
            completeness=total,
            clarity=total,
            alignment=total,
            total=total,
            feedback="feedback",
        ),
    )


class PlannerTests(unittest.TestCase):
    def test_low_score_decreases_difficulty_and_repeats_weak_topic(self):
        state = InterviewState(
            role=RoleCode.MLE,
            current_round=1,
            max_rounds=3,
            difficulty=Difficulty.MEDIUM,
            topic=Topic.RAG,
            history=[_round(Topic.RAG, 4.0)],
            skill_signals={"rag": 4.0},
        )

        planned = plan_next_round(state)

        self.assertEqual(planned.difficulty, Difficulty.EASY)
        self.assertEqual(planned.topic, Topic.RAG)

    def test_high_score_increases_difficulty_and_advances_topic(self):
        state = InterviewState(
            role=RoleCode.MLE,
            current_round=1,
            max_rounds=3,
            difficulty=Difficulty.MEDIUM,
            topic=Topic.ML,
            history=[_round(Topic.ML, 8.5)],
            skill_signals={"ml": 8.5},
        )

        planned = plan_next_round(state)

        self.assertEqual(planned.difficulty, Difficulty.HARD)
        self.assertEqual(planned.topic, Topic.RAG)


if __name__ == "__main__":
    unittest.main()
