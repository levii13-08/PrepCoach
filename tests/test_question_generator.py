import json
import unittest
from unittest.mock import patch

from app.generation.question_generator import QuestionGenerationRequest, generate_question_set


class QuestionGeneratorTests(unittest.TestCase):
    def test_generate_question_set_retries_until_valid_json(self):
        responses = iter(
            [
                "not json",
                json.dumps(
                    [
                        {
                            "question": "How would you design a RAG pipeline for interview coaching?",
                            "topic": "rag",
                            "difficulty": "medium",
                            "role_tags": ["GENAI"],
                            "question_type": "system_design",
                            "expected_points": ["retrieval strategy", "grounding and evaluation"],
                            "source": "rag.txt",
                        }
                    ]
                ),
            ]
        )

        with patch(
            "app.generation.question_generator.retrieve",
            return_value=[
                {
                    "content": "RAG systems combine retrieval, chunking, embeddings, and grounded generation.",
                    "metadata": {"filename": "rag.txt"},
                }
            ],
        ):
            request = QuestionGenerationRequest(
                role="Generative AI Engineer",
                num_questions=1,
                topic="rag",
                difficulty="medium",
                use_multi_query=False,
                use_hybrid=False,
                use_rerank=False,
            )
            result = generate_question_set(request, llm_generate=lambda prompt: next(responses))

        self.assertEqual(result.parse_attempts, 2)
        self.assertEqual(result.questions[0].topic, "rag")
        self.assertEqual(
            result.questions[0].expected_points,
            ["retrieval strategy", "grounding and evaluation"],
        )

    def test_generate_question_set_reports_empty_retrieval(self):
        with patch("app.generation.question_generator.retrieve", return_value=[]):
            request = QuestionGenerationRequest(
                role="Machine Learning Engineer",
                num_questions=1,
                topic="ml",
                difficulty="easy",
                use_multi_query=False,
                use_hybrid=False,
                use_rerank=False,
            )
            result = generate_question_set(
                request,
                llm_generate=lambda prompt: json.dumps(
                    [
                        {
                            "question": "What is overfitting and how would you reduce it?",
                            "topic": "ml",
                            "difficulty": "easy",
                            "role_tags": ["MLE"],
                            "question_type": "ml",
                            "expected_points": ["generalization gap", "regularization or validation"],
                            "source": "fallback: insufficient retrieved context",
                        }
                    ]
                ),
            )

        self.assertIsNotNone(result.retrieval_warning)
        self.assertTrue(result.questions[0].source.startswith("fallback:"))


if __name__ == "__main__":
    unittest.main()
