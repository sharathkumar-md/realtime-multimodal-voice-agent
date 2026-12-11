"""In-process, per-session publish/subscribe bus on bounded asyncio queues.

Stages never call each other: they publish events and consume their own Subscription.
Each subscription has its own bounded queue and overflow policy, so a slow consumer
(e.g. the UI forwarder) can never stall a latency-critical one (e.g. VAD).
"""
from __future__ import annotations

import asyncio
import logging
from typing import AsyncIterator

from agent.core.events import Event
from agent.core.tracer import Tracer

logger = logging.getLogger(__name__)


class Subscription:
    def __init__(self, name: str, types: tuple[type[Event], ...], maxsize: int, drop_oldest: bool) -> None:
        self.name = name
        self.types = types
        self.drop_oldest = drop_oldest
        self.queue: asyncio.Queue[Event] = asyncio.Queue(maxsize)
        self.dropped = 0

    def offer(self, event: Event) -> None:
        try:
            self.queue.put_nowait(event)
            return
        except asyncio.QueueFull:
            pass
        if self.drop_oldest:
            try:
                self.queue.get_nowait()
            except asyncio.QueueEmpty:
                pass
            self.queue.put_nowait(event)
        self.dropped += 1
        if self.dropped in (1, 10, 100) or self.dropped % 1000 == 0:
            logger.warning("Subscription %r full (maxsize=%d): %d events dropped (%s policy)",
                           self.name, self.queue.maxsize, self.dropped,
                           "drop-oldest" if self.drop_oldest else "drop-newest")

    async def get(self) -> Event:
        return await self.queue.get()

    def __aiter__(self) -> AsyncIterator[Event]:
        return self._iter()

    async def _iter(self) -> AsyncIterator[Event]:
        while True:
            yield await self.queue.get()


class EventBus:
    def __init__(self, session_id: str, tracer: Tracer | None = None) -> None:
        self.session_id = session_id
        self.tracer = tracer
        self._subs: list[Subscription] = []

    def subscribe(self, name: str, *types: type[Event], maxsize: int = 256,
                  drop_oldest: bool = False) -> Subscription:
        sub = Subscription(name, types or (Event,), maxsize, drop_oldest)
        self._subs.append(sub)
        logger.debug("[%s] %s subscribed to %s", self.session_id, name, [t.__name__ for t in sub.types])
        return sub

    def unsubscribe(self, sub: Subscription) -> None:
        if sub in self._subs:
            self._subs.remove(sub)

    def publish(self, event: Event) -> None:
        if not event.session_id:
            event.session_id = self.session_id
        if self.tracer is not None and event.TRACE:
            self.tracer.record(event)
        for sub in self._subs:
            if isinstance(event, sub.types):
                sub.offer(event)
