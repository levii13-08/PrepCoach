import unittest
from datetime import date

from app.coaching.skill_gap import analyze_skill_gaps
from app.schemas.data_models import Difficulty, JobDescription, RoleCode
from app.schemas.evaluation import EvaluationScore
from app.schemas.interview_state import RoundRecord, RoundType


def _score(total: float) -> EvaluationScore:
    return EvaluationScore(
        correctness=total,
        completeness=total,
        clarity=total,
        alignment=total,
        total=total,
        feedback="feedback",
    )


def _round(round_number: int, topic: str, question: str, total: float, doc_ids: list[str]) -> RoundRecord:
    return RoundRecord(
        round=round_number,
        round_type=RoundType.THEORY,
        topic=topic,
        difficulty=Difficulty.MEDIUM,
        question=question,
        user_answer="answer",
        expected_points=["expected point"],
        scores=_score(total),
        retrieved_doc_ids=doc_ids,
    )


class SkillGapTests(unittest.TestCase):
    def test_report_groups_missing_weak_and_strong_with_citations(self):
        job = JobDescription(
            id="job-1",
            role=RoleCode.GENAI,
            role_title="GenAI Engineer",
            skills=["RAG", "PyTorch", "MLOps"],
            requirements=(
                "Need hands-on RAG systems in production. "
                "PyTorch experience is required for training and fine-tuning. "
                "MLOps ownership is a plus."
            ),
            source="jobs.csv",
            source_url="https://example.com/jobs/1",
            collected_at=date(2026, 6, 10),
        )
        history = [
            _round(2, "rag", "How would you evaluate a RAG pipeline?", 5.2, ["tech-doc-7"]),
            _round(3, "deep_learning", "How does PyTorch autograd work?", 8.4, ["tech-doc-9"]),
        ]

        report = analyze_skill_gaps(
            job=job,
            skill_signals={"rag": 5.2, "deep_learning": 8.4},
            history=history,
        )

        self.assertEqual([gap.skill for gap in report.missing], ["MLOps"])
        self.assertEqual([gap.skill for gap in report.weak], ["RAG"])
        self.assertEqual([gap.skill for gap in report.strong], ["PyTorch"])

        weak_gap = report.weak[0]
        self.assertEqual(weak_gap.evidence[0].source, "job_description")
        self.assertEqual(weak_gap.evidence[0].citation, "https://example.com/jobs/1")
        self.assertEqual(weak_gap.evidence[1].citation, "skill_signals[rag]")
        self.assertEqual(weak_gap.evidence[2].citation, "round 2 | tech-doc-7")
        self.assertEqual(weak_gap.evidence[2].doc_ids, ["tech-doc-7"])

    def test_aliases_deduplicate_same_underlying_signal(self):
        report = analyze_skill_gaps(
            job={
                "role": "MLE",
                "skills": ["Machine Learning", "ML", "Deep Learning"],
                "requirements": "Machine learning fundamentals and deep learning experience required.",
                "source": "seed",
            },
            skill_signals={"ml": 7.0, "deep_learning": 8.0},
        )

        self.assertEqual(len(report.developing), 1)
        self.assertEqual(report.developing[0].signal_key, "ml")
        self.assertEqual(len(report.strong), 1)
        self.assertEqual(report.strong[0].signal_key, "deep_learning")


if __name__ == "__main__":
    unittest.main()
