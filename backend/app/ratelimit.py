"""In-process login throttling shared by the SQLite and FastAPI paths.

Best effort by design: state lives in this process and resets on restart, and
each worker keeps its own counters. That still blunts online password guessing;
a multi-worker deployment that wants a global limit needs a shared store
(e.g. Redis) later.

Two windows are kept: a tight one per account and a looser one per client
address, so one attacker cannot lock out an account from elsewhere, and many
account guesses from one address are still slowed down.
"""
from __future__ import annotations

import threading
import time
from collections import deque


class SlidingWindowLimiter:
    """Counts failures per key inside a sliding window."""

    def __init__(self, limit: int = 5, window_seconds: int = 300,
                 clock=time.monotonic):
        self.limit = limit
        self.window = window_seconds
        self._clock = clock
        self._lock = threading.Lock()
        self._failures: dict[str, deque[float]] = {}

    def _prune(self, key: str, now: float) -> deque[float]:
        attempts = self._failures.get(key)
        if attempts is None:
            return deque()
        while attempts and now - attempts[0] >= self.window:
            attempts.popleft()
        if not attempts:
            self._failures.pop(key, None)
        return attempts

    def retry_after(self, key: str) -> int:
        """Seconds to wait before the next attempt; 0 when allowed."""
        now = self._clock()
        with self._lock:
            attempts = self._prune(key, now)
            if len(attempts) < self.limit:
                return 0
            return max(1, int(self.window - (now - attempts[0])) + 1)

    def fail(self, key: str) -> None:
        now = self._clock()
        with self._lock:
            attempts = self._prune(key, now)
            attempts.append(now)
            self._failures[key] = attempts

    def succeed(self, key: str) -> None:
        with self._lock:
            self._failures.pop(key, None)

    def reset(self) -> None:
        with self._lock:
            self._failures.clear()


account_limiter = SlidingWindowLimiter(limit=5, window_seconds=300)
address_limiter = SlidingWindowLimiter(limit=20, window_seconds=300)


def login_retry_after(email: str, client_ip: str | None = None) -> int:
    retry = account_limiter.retry_after(f"email:{email.strip().lower()}")
    if client_ip:
        retry = max(retry, address_limiter.retry_after(f"ip:{client_ip}"))
    return retry


def record_login_failure(email: str, client_ip: str | None = None) -> None:
    account_limiter.fail(f"email:{email.strip().lower()}")
    if client_ip:
        address_limiter.fail(f"ip:{client_ip}")


def record_login_success(email: str, client_ip: str | None = None) -> None:
    account_limiter.succeed(f"email:{email.strip().lower()}")
    if client_ip:
        address_limiter.succeed(f"ip:{client_ip}")


def reset_login_limits() -> None:
    account_limiter.reset()
    address_limiter.reset()
