"""
Async rate limiters for LLM API calls.

Implements the token bucket algorithm for precise rate limiting.
Supports both request-rate limiting and token-budget limiting.

Token Bucket Algorithm:
    - A bucket holds up to ``capacity`` tokens.
    - Tokens refill at ``rate`` tokens/second.
    - Each request consumes 1 (or N) tokens.
    - If the bucket is empty, callers wait until enough tokens refill.

This is the standard approach used by API gateways and is more burst-friendly
than a simple fixed-window counter.
"""

from __future__ import annotations

import asyncio
import logging
import time
from typing import Any

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Token bucket rate limiter
# ---------------------------------------------------------------------------


class TokenBucketRateLimiter:
    """
    Async token bucket rate limiter.

    The bucket starts full.  Each ``acquire()`` call drains 1 token.
    Tokens refill continuously at the configured rate.

    Thread/task-safe: uses an asyncio.Lock to prevent race conditions
    between concurrent coroutines.

    Example::

        limiter = TokenBucketRateLimiter(rate=10.0, capacity=10.0)

        async def make_request():
            await limiter.acquire()
            # ... safe to call API here

        # 20 concurrent tasks will be serialised at 10 req/sec
        await asyncio.gather(*(make_request() for _ in range(20)))
    """

    def __init__(
        self,
        rate: float,
        capacity: float | None = None,
        initial_tokens: float | None = None,
    ) -> None:
        """
        Args:
            rate: Token refill rate (tokens per second).
            capacity: Maximum bucket capacity. Defaults to ``rate`` (1-second burst).
            initial_tokens: Starting token count. Defaults to full capacity.
        """
        if rate <= 0:
            raise ValueError(f"Rate must be positive, got {rate}")

        self.rate = rate
        self.capacity = capacity if capacity is not None else rate
        self._tokens = initial_tokens if initial_tokens is not None else self.capacity
        self._last_refill = time.monotonic()
        self._lock = asyncio.Lock()

    async def acquire(self, tokens: float = 1.0) -> None:
        """
        Wait until *tokens* tokens are available, then consume them.

        Args:
            tokens: Number of tokens to consume (default 1.0).
        """
        while True:
            async with self._lock:
                self._refill()
                if self._tokens >= tokens:
                    self._tokens -= tokens
                    return
                # Calculate sleep time to accumulate enough tokens
                deficit = tokens - self._tokens
                wait_time = deficit / self.rate

            # Sleep outside the lock to avoid blocking other tasks
            await asyncio.sleep(wait_time)

    def try_acquire(self, tokens: float = 1.0) -> bool:
        """
        Non-blocking attempt to acquire tokens.

        Args:
            tokens: Tokens to consume.

        Returns:
            True if tokens were available and consumed; False otherwise.
        """
        self._refill()
        if self._tokens >= tokens:
            self._tokens -= tokens
            return True
        return False

    def _refill(self) -> None:
        """
        Refill the bucket based on elapsed time.

        Called before every acquire to bring the bucket up to date.
        """
        now = time.monotonic()
        elapsed = now - self._last_refill
        new_tokens = elapsed * self.rate
        self._tokens = min(self.capacity, self._tokens + new_tokens)
        self._last_refill = now

    @property
    def available_tokens(self) -> float:
        """Current available tokens (after virtual refill, without locking)."""
        self._refill()
        return self._tokens

    def reset(self) -> None:
        """Reset the bucket to full capacity."""
        self._tokens = self.capacity
        self._last_refill = time.monotonic()

    def __repr__(self) -> str:
        return (
            f"TokenBucketRateLimiter("
            f"rate={self.rate}/s, "
            f"capacity={self.capacity}, "
            f"available={self._tokens:.1f})"
        )


# ---------------------------------------------------------------------------
# Composite rate limiter (request + token budget)
# ---------------------------------------------------------------------------


class AsyncRateLimiter:
    """
    Composite rate limiter supporting both request-rate and token-budget limits.

    Most LLM APIs enforce two independent limits:
    1. Requests per minute (RPM).
    2. Tokens per minute (TPM).

    This limiter enforces both simultaneously.

    Example::

        limiter = AsyncRateLimiter(
            requests_per_minute=60,
            tokens_per_minute=90_000,
        )

        async def call(prompt_tokens: int):
            await limiter.acquire(tokens=prompt_tokens)
            # Make the API call here
    """

    def __init__(
        self,
        requests_per_minute: float = 60.0,
        tokens_per_minute: float = 90_000.0,
    ) -> None:
        """
        Args:
            requests_per_minute: Maximum API requests per minute.
            tokens_per_minute: Maximum tokens consumed per minute.
        """
        self._request_limiter = TokenBucketRateLimiter(
            rate=requests_per_minute / 60.0,
            capacity=requests_per_minute,
        )
        self._token_limiter = TokenBucketRateLimiter(
            rate=tokens_per_minute / 60.0,
            capacity=tokens_per_minute,
        )
        self.requests_per_minute = requests_per_minute
        self.tokens_per_minute = tokens_per_minute

    async def acquire(self, tokens: float = 1.0) -> None:
        """
        Acquire a request slot AND a token budget slot concurrently.

        Args:
            tokens: Number of tokens this request will consume (prompt + completion estimate).
        """
        await asyncio.gather(
            self._request_limiter.acquire(1.0),
            self._token_limiter.acquire(max(1.0, tokens)),
        )

    def reset(self) -> None:
        """Reset both limiters to full capacity."""
        self._request_limiter.reset()
        self._token_limiter.reset()

    def __repr__(self) -> str:
        return (
            f"AsyncRateLimiter("
            f"rpm={self.requests_per_minute}, "
            f"tpm={self.tokens_per_minute})"
        )


# ---------------------------------------------------------------------------
# Sliding window rate limiter (alternative implementation)
# ---------------------------------------------------------------------------


class SlidingWindowRateLimiter:
    """
    Sliding window rate limiter for more accurate request rate enforcement.

    Tracks request timestamps in a deque and rejects/delays requests when
    the window is full.  Less bursty than the token bucket.

    Example::

        limiter = SlidingWindowRateLimiter(max_requests=60, window_seconds=60.0)
        await limiter.acquire()
    """

    def __init__(self, max_requests: int, window_seconds: float = 60.0) -> None:
        """
        Args:
            max_requests: Maximum requests allowed in the sliding window.
            window_seconds: Window duration in seconds.
        """
        from collections import deque

        self.max_requests = max_requests
        self.window = window_seconds
        self._timestamps: Any = deque()
        self._lock = asyncio.Lock()

    async def acquire(self) -> None:
        """Wait until a request slot is available in the sliding window."""
        while True:
            async with self._lock:
                now = time.monotonic()
                # Evict timestamps outside the window
                while self._timestamps and self._timestamps[0] < now - self.window:
                    self._timestamps.popleft()

                if len(self._timestamps) < self.max_requests:
                    self._timestamps.append(now)
                    return

                # Calculate sleep until oldest request expires
                oldest = self._timestamps[0]
                wait_time = (oldest + self.window) - now

            await asyncio.sleep(max(0.0, wait_time))

    @property
    def current_rate(self) -> float:
        """Current requests per second within the window."""
        now = time.monotonic()
        recent = sum(1 for t in self._timestamps if t >= now - self.window)
        return recent / self.window if self.window > 0 else 0.0
