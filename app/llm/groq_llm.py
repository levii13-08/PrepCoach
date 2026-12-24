from langchain_groq import ChatGroq

from app.config import GROQ_API_KEY, LLM_MODEL, LLM_TEMPERATURE, LLM_TEMPERATURE_EVAL, PUBLIC_DEMO
from app.llm.demo_quota import MAX_COMPLETION_TOKENS, record_usage, reserve_attempt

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


def _invoke(prompt: str, temperature: float) -> str:
    client = _build_llm(temperature=temperature)
    reservation = reserve_attempt(prompt) if PUBLIC_DEMO else None
    response = client.invoke(prompt)
    if reservation:
        usage = getattr(response, "usage_metadata", None) or response.response_metadata.get("token_usage", {})
        record_usage(reservation, usage.get("total_tokens") or 0)
    return response.content


def generate(prompt: str) -> str:
    return _invoke(prompt, LLM_TEMPERATURE)


def generate_eval(prompt: str) -> str:
    return _invoke(prompt, LLM_TEMPERATURE_EVAL)
