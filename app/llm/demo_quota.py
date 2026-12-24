"""Bound outbound requests from the hosted demo."""

import math
import sqlite3
import time

from app.config import MEMORY_DB_PATH

MAX_COMPLETION_TOKENS = 1024


class DemoQuotaExceeded(RuntimeError):
    """The public app's local quota rejected a request."""

    def __init__(self, message: str, retry_at: float | None = None):
        super().__init__(message)
        self.retry_at = retry_at


def reserve_attempt(prompt: str) -> tuple[int, float]:
    import tiktoken

    # GPT-OSS uses the o200k vocabulary. Leave headroom for chat framing.
    encoding = tiktoken.get_encoding("o200k_base")
    tokens = len(encoding.encode_ordinary(prompt)) + MAX_COMPLETION_TOKENS + 128
    if tokens > 6000:
        raise DemoQuotaExceeded("This request is too long for the demo. Shorten the answer or change topics.")
    MEMORY_DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(MEMORY_DB_PATH.with_name("demo_quota.sqlite3")) as db:
        db.execute("BEGIN IMMEDIATE")
        now = time.time()
        db.execute("CREATE TABLE IF NOT EXISTS attempts (started REAL, tokens INTEGER)")
        db.execute("DELETE FROM attempts WHERE started <= ?", (now - 86400,))
        retry_at = now
        for window, request_limit, token_limit in ((60, 8, 6000), (86400, 80, 160000)):
            rows = db.execute(
                "SELECT started, tokens FROM attempts WHERE started > ? ORDER BY started",
                (now - window,),
            ).fetchall()
            used = sum(cost for _, cost in rows)
            for i, (started, cost) in enumerate(rows):
                if len(rows) - i < request_limit and used + tokens <= token_limit:
                    break
                retry_at = max(retry_at, started + window)
                used -= cost
        if retry_at > now:
            seconds = math.ceil(retry_at - now)
            wait = f"{seconds} sec" if seconds < 60 else f"{math.ceil(seconds / 60)} min"
            raise DemoQuotaExceeded(f"Shared demo limit reached. Try again in {wait}.", retry_at)
        row = db.execute("INSERT INTO attempts VALUES (?, ?)", (now, tokens))
        return row.lastrowid, now


def record_usage(reservation: tuple[int, float], tokens: int) -> None:
    # Preserve the request count and replace only its estimated token cost.
    if tokens > 0:
        with sqlite3.connect(MEMORY_DB_PATH.with_name("demo_quota.sqlite3")) as db:
            db.execute("UPDATE attempts SET tokens=? WHERE rowid=? AND started=?", (tokens, *reservation))
