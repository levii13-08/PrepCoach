from typing import List, Dict

QUESTION_GEN_TEMPLATE = """You are an expert interview question generator for {role} positions.

Use the following context from job descriptions, technical documentation, and existing interview questions to generate relevant, grounded interview questions.

Context:
{context}

Generate {num_questions} interview questions for a {role} position. For each question:
1. Make it specific to the skills and technologies mentioned in the context
2. Include the ideal answer or key points to cover
3. Note which source document informed this question

Format each question as:
Q: [question]
A: [ideal answer / key points]
Source: [which part of the context inspired this]
"""


def build_prompt(role: str, context: str, num_questions: int = 5) -> str:
    return QUESTION_GEN_TEMPLATE.format(
        role=role,
        context=context,
        num_questions=num_questions,
    )
