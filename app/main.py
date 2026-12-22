"""Phase 4: Interview question generation pipeline."""

from typing import Optional

from app.config import COLLECTION_TECH_DOCS, RAG_USE_HYBRID, RAG_USE_MULTI_QUERY, RAG_USE_RERANK
from app.generation.question_generator import QuestionGenerationRequest, generate_question_set


def run_pipeline(
    role: str = "Machine Learning Engineer",
    num_questions: int = 5,
    topic: Optional[str] = None,
    difficulty: Optional[str] = None,
    collection: str = COLLECTION_TECH_DOCS,
    use_multi_query: Optional[bool] = None,
    use_hybrid: Optional[bool] = None,
    use_rerank: Optional[bool] = None,
) -> dict:
    request = QuestionGenerationRequest(
        role=role,
        num_questions=num_questions,
        topic=topic,
        difficulty=difficulty,
        collection=collection,
        use_multi_query=use_multi_query if use_multi_query is not None else RAG_USE_MULTI_QUERY,
        use_hybrid=use_hybrid if use_hybrid is not None else RAG_USE_HYBRID,
        use_rerank=use_rerank if use_rerank is not None else RAG_USE_RERANK,
    )
    response = generate_question_set(request)

    return {
        "role": response.role,
        "difficulty": response.difficulty.value,
        "topic": response.topic.value if response.topic else "any",
        "num_questions": len(response.questions),
        "retrieval_warning": response.retrieval_warning,
        "parse_attempts": response.parse_attempts,
        "questions": [q.model_dump() for q in response.questions],
    }


if __name__ == "__main__":
    result = run_pipeline(
        role="Machine Learning Engineer",
        num_questions=5,
        topic="rag",
        difficulty="medium",
        collection=COLLECTION_TECH_DOCS,
        use_hybrid=True,
        use_multi_query=True,
        use_rerank=True,
    )
    for i, q in enumerate(result["questions"], 1):
        print(f"\n--- Question {i} ---")
        print(f"Q: {q['question']}")
        print(f"Type: {q['question_type']} | Topic: {q['topic']} | Difficulty: {q['difficulty']}")
        print(f"Role tags: {', '.join(q['role_tags'])}")
        print(f"Points: {q['expected_points']}")
        print(f"Source: {q['source']}")
