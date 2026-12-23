from langchain_groq import ChatGroq

from app.config import GROQ_API_KEY, LLM_MODEL, LLM_TEMPERATURE, LLM_TEMPERATURE_EVAL, PUBLIC_DEMO
from app.llm.demo_quota import MAX_COMPLETION_TOKENS, reserve_attempt

_PLACEHOLDER_KEYS = {
    "",
    "your_groq_api_key_here",
    "changeme",
    "replace_me",
}


def has_valid_groq_key() -> bool:
    return GROQ_API_KEY.strip() not in _PLACEHOLDER_KEYS


def _require_groq_key() -> str:
    key = GROQ_API_KEY.strip()
    if key in _PLACEHOLDER_KEYS:
        raise RuntimeError(
            "Missing valid GROQ_API_KEY. Update .env with a real Groq API key before using --no-mock-llm."
        )
    return key


def _build_llm(*, temperature: float) -> ChatGroq:
    return ChatGroq(
        model=LLM_MODEL,
        temperature=temperature,
        api_key=_require_groq_key(),
        **({"max_tokens": MAX_COMPLETION_TOKENS, "max_retries": 0, "timeout": 20} if PUBLIC_DEMO else {}),
    )


def generate(prompt: str) -> str:
    if PUBLIC_DEMO:
        reserve_attempt(prompt)
    response = _build_llm(temperature=LLM_TEMPERATURE).invoke(prompt)
    return response.content


def generate_eval(prompt: str) -> str:
    if PUBLIC_DEMO:
        reserve_attempt(prompt)
    response = _build_llm(temperature=LLM_TEMPERATURE_EVAL).invoke(prompt)
    return response.content
