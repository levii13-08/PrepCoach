# Question generation (Phase 4)

`question_generator.py` exposes the structured generation API:

- `QuestionGenerationRequest` validates role, topic, difficulty, question count, collection, and RAG flags.
- `generate_question_set()` retrieves context, prompts the LLM for strict JSON, validates with Pydantic, and retries invalid output up to 3 times.
- `generate_questions()` remains as a compatibility wrapper returning only `InterviewQuestion` objects.

Returned questions follow the `InterviewQuestion` contract in [docs/data_schema.md](../../docs/data_schema.md).
