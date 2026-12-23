"""Bound outbound requests from the hosted demo."""

import sqlite3
import time

from app.config import MEMORY_DB_PATH

MAX_COMPLETION_TOKENS = 1024


class DemoQuotaExceeded(RuntimeError):
    """The public app's local quota rejected a request."""


def reserve_attempt(prompt: str) -> None:
    now = time.time()
    import tiktoken

    # GPT-OSS uses the o200k vocabulary. Leave headroom for chat framing.
    encoding = tiktoken.get_encoding("o200k_base")
    tokens = len(encoding.encode_ordinary(prompt)) + MAX_COMPLETION_TOKENS + 256
    MEMORY_DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(MEMORY_DB_PATH.with_name("demo_quota.sqlite3")) as db:
        db.execute("BEGIN IMMEDIATE")
        db.execute("CREATE TABLE IF NOT EXISTS attempts (started REAL, tokens INTEGER)")
        db.execute("DELETE FROM attempts WHERE started <= ?", (now - 86400,))
        for window, request_limit, token_limit in ((60, 8, 6000), (86400, 80, 160000)):
            count, used = db.execute(
                "SELECT COUNT(*), COALESCE(SUM(tokens), 0) FROM attempts WHERE started > ?",
                (now - window,),
            ).fetchone()
            if count >= request_limit or used + tokens > token_limit:
                raise DemoQuotaExceeded("Live interview quota is temporarily unavailable.")
        db.execute("INSERT INTO attempts VALUES (?, ?)", (now, tokens))
