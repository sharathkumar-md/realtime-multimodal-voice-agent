"""Streaming answer generation on Groq, the only network hop on the latency-critical path.

Latency measures:
* long-lived keep-alive HTTP/2-capable connection pool (httpx default keep-alive is only 5 s, which would
  force a fresh TLS handshake on almost every turn);
* `preconnect()` when the user starts speaking, so the connection is warm by the time the turn ends;
* reasoning disabled (`reasoning_effort=none` / `low` depending on model);
* SDK auto-retries disabled (they silently sleep up to ~20 s on 429); a first-token timeout fails over
  to the next model in the chain instead.
"""
from __future__ import annotations

import asyncio
import logging
import re
import time
from typing import AsyncIterator

import httpx

from agent.core.config import Settings

logger = logging.getLogger(__name__)


class LLMError(Exception):
    pass


_RETRY_IN = re.compile(r"try again in (?:(\d+)h)?(?:(\d+)m)?(?:([\d.]+)s)?")


def retry_after_s(message: str) -> float | None:
    """Parse Groq's 'Please try again in 1h2m3.4s' (429 body) into seconds."""
    m = _RETRY_IN.search(message)
    if not m or not any(m.groups()):
        return None
    h, mnt, sec = m.groups()
    return int(h or 0) * 3600 + int(mnt or 0) * 60 + float(sec or 0)


def _reasoning_kwargs(model: str) -> dict:
    if "gpt-oss" in model:
        return {"reasoning_effort": "low"}
    if "qwen" in model:
        return {"reasoning_effort": "none"}
    return {}


async def _close_quietly(stream) -> None:
    try:
        await stream.close()
    except Exception:  # noqa: BLE001
        logger.debug("closing Groq stream failed", exc_info=True)


class GroqLLM:
    def __init__(self, api_key: str, settings: Settings) -> None:
        from groq import AsyncGroq

        self.settings = settings
        self.models = [m.strip() for m in settings.llm_models.split(",") if m.strip()]
        self._http = httpx.AsyncClient(
            timeout=httpx.Timeout(20.0, connect=5.0),
            limits=httpx.Limits(max_keepalive_connections=8, keepalive_expiry=300.0),
        )
        self.client = AsyncGroq(api_key=api_key, max_retries=0, http_client=self._http)
        self.failovers = 0
        self._last_used = 0.0
        self.last_rate_limited = 0.0
        self.hedges = 0
        self.cooldown_until: dict[str, float] = {}  # model -> monotonic time its rate limit clears
        self.skipped_rate_limited = 0
        self.hedge_wins = [0, 0]  # [primary, duplicate] wins among hedged requests
        logger.info("GroqLLM ready: models=%s", self.models)

    async def preconnect(self) -> None:
        """Warm the TLS connection (cheap GET) if it may have gone idle."""
        if time.monotonic() - self._last_used < 20.0:
            return
        t0 = time.perf_counter()
        try:
            await self.client.models.list()
            self._last_used = time.monotonic()
            logger.debug("Groq preconnect %.0f ms", (time.perf_counter() - t0) * 1000)
        except Exception as exc:  # noqa: BLE001
            logger.warning("Groq preconnect failed: %r", exc)

    async def warm_up(self) -> None:
        t0 = time.perf_counter()
        try:
            async for _ in self.stream([{"role": "user", "content": "Say OK."}], max_tokens=3):
                pass
            logger.info("Groq warm-up done in %.0f ms", (time.perf_counter() - t0) * 1000)
        except Exception as exc:  # noqa: BLE001
            logger.warning("Groq warm-up failed: %r", exc)

    async def _open_first(self, model: str, messages: list[dict], max_tokens: int) -> tuple:
        """Open a completion stream and read up to the first non-empty text delta.
        Returns (stream, iterator, first_delta); closes the stream if cancelled or failed."""
        stream = await self.client.chat.completions.create(
            model=model, messages=messages, stream=True, max_tokens=max_tokens,
            temperature=self.settings.llm_temperature, **_reasoning_kwargs(model),
        )
        try:
            iterator = stream.__aiter__()
            finish = None
            while True:
                try:
                    chunk = await iterator.__anext__()
                except StopAsyncIteration:
                    raise LLMError(f"{model} returned an empty completion (finish_reason={finish})") from None
                if not chunk.choices:
                    continue
                finish = chunk.choices[0].finish_reason or finish
                delta = chunk.choices[0].delta.content
                if delta and delta.strip():
                    return stream, iterator, delta
        except BaseException:
            await _close_quietly(stream)
            raise

    async def _first_token(self, model: str, messages: list[dict], max_tokens: int, timeout: float,
                           hedge_after_s: float | None) -> tuple:
        """Race for the first token. If none arrived after `hedge_after_s`, a duplicate request is sent
        ("hedged request", Dean & Barroso, The Tail at Scale) and whichever answers first wins; the loser
        is cancelled / closed. Costs extra tokens only on slow requests. A fast failure (e.g. 429) is
        raised immediately without hedging."""
        loop = asyncio.get_running_loop()
        start = loop.time()
        deadline = start + timeout
        tasks = [asyncio.create_task(self._open_first(model, messages, max_tokens))]
        hedged = hedge_after_s is None
        winner: asyncio.Task | None = None
        last_exc: BaseException | None = None
        try:
            while winner is None:
                now = loop.time()
                if now >= deadline:
                    raise asyncio.TimeoutError()
                wake = deadline if hedged else min(deadline, start + hedge_after_s)
                pending = [t for t in tasks if not t.done()]
                if pending:
                    await asyncio.wait(pending, timeout=max(0.0, wake - now), return_when=asyncio.FIRST_COMPLETED)
                for i, t in enumerate(tasks):
                    if t.done() and not t.cancelled():
                        if t.exception() is None:
                            winner = t
                            if len(tasks) > 1:
                                self.hedge_wins[i] += 1
                            break
                        last_exc = t.exception()
                if winner is not None:
                    break
                if all(t.done() for t in tasks):
                    raise last_exc or LLMError(f"{model}: no result")
                if not hedged and loop.time() >= start + hedge_after_s:
                    hedged = True
                    self.hedges += 1
                    logger.info("Groq %s: no first token after %.0f ms, sending hedged duplicate request",
                                model, hedge_after_s * 1000)
                    tasks.append(asyncio.create_task(self._open_first(model, messages, max_tokens)))
            return winner.result()
        finally:
            for t in tasks:
                if t is winner:
                    continue
                if not t.done():
                    t.cancel()
                elif not t.cancelled() and t.exception() is None:
                    await _close_quietly(t.result()[0])

    async def stream(self, messages: list[dict], max_tokens: int | None = None,
                     model_out: list[str] | None = None, models: list[str] | None = None,
                     first_token_timeout_s: float | None = None, hedge: bool = True) -> AsyncIterator[str]:
        """Yield text deltas. Fails over to the next model on error, first-token timeout or an empty
        completion (only before any token was yielded, so output is never duplicated)."""
        import groq

        timeout = first_token_timeout_s or self.settings.llm_first_token_timeout_s
        hedge_after = self.settings.llm_hedge_after_s if hedge and self.settings.llm_hedge_after_s > 0 else None
        max_tokens = max_tokens or self.settings.llm_max_tokens
        last_exc: Exception | None = None
        queue = list(models or self.models)
        retried_connection = False
        while queue:
            model = queue.pop(0)
            first = True
            wait = self.cooldown_until.get(model, 0.0) - time.monotonic()
            if wait > 0 and queue:
                # known to be rate limited (e.g. free-tier daily tokens): don't spend a round trip on a 429
                logger.info("Groq %s rate limited for another %.0f s; using %s", model, wait, queue[0])
                self.skipped_rate_limited += 1
                continue
            try:
                stream, iterator, delta = await self._first_token(model, messages, max_tokens, timeout, hedge_after)
                try:
                    if model_out is not None:
                        model_out.append(model)
                    first = False
                    yield delta
                    while True:
                        try:
                            chunk = await iterator.__anext__()
                        except StopAsyncIteration:
                            break
                        if chunk.choices and chunk.choices[0].delta.content:
                            yield chunk.choices[0].delta.content
                finally:
                    await _close_quietly(stream)
                self._last_used = time.monotonic()
                return
            except asyncio.CancelledError:
                raise
            except (asyncio.TimeoutError, groq.APIError, httpx.HTTPError, LLMError) as exc:
                if not first:
                    # text was already yielded (and maybe spoken): never restart on another model
                    raise LLMError(f"{model} stream broke mid-answer: {exc!r}") from exc
                last_exc = exc
                if isinstance(exc, groq.APIConnectionError) and not retried_connection:
                    # usually a pooled keep-alive connection the server already closed: retry once, fresh
                    retried_connection = True
                    logger.warning("Groq %s connection error (%r); retrying once on a new connection", model, exc)
                    queue.insert(0, model)
                    continue
                self.failovers += 1
                logger.warning("Groq model %s failed before first token (%r); failing over", model, exc)
                if isinstance(exc, groq.RateLimitError):
                    self.last_rate_limited = time.monotonic()
                    after = retry_after_s(str(exc))
                    if after:
                        self.cooldown_until[model] = time.monotonic() + min(after, 3600.0)
                        logger.warning("Groq %s rate limited: skipping it for %.0f s", model, min(after, 3600.0))
                continue
        raise LLMError(f"all LLM models failed: {last_exc!r}")

    async def close(self) -> None:
        await self._http.aclose()
