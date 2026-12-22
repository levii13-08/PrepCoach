import json
import unittest

from app.evaluation.evaluator import EvaluationRequest, evaluate_answer


class EvaluatorTests(unittest.TestCase):
    def test_evaluate_answer_retries_until_valid_json(self):
        responses = iter(
            [
                "not json",
                json.dumps(
                    {
                        "correctness": 8,
                        "completeness": 7,
                        "clarity": 6,
                        "alignment": 9,
                        "total": 7.65,
                        "feedback": "Good answer; add sharper implementation detail.",
                    }
                ),
            ]
        )

        result = evaluate_answer(
            EvaluationRequest(
                question="How would you evaluate a RAG system?",
                expected_points=["retrieval quality", "answer faithfulness"],
                user_answer="I would measure retrieval quality and answer faithfulness.",
                role="Generative AI Engineer",
                topic="rag",
                difficulty="medium",
            ),
            llm_generate=lambda prompt: next(responses),
        )

        self.assertEqual(result.total, 7.65)
        self.assertEqual(result.correctness, 8)


if __name__ == "__main__":
    unittest.main()
