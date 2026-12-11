"""Per-session JSONL trace of every (traceable) event and custom metric marks.

One line per record: {"t_ns", "t_rel_ms", "kind": "event"|"mark", "name", ...fields}.
Benchmarks and the report are computed from these files, so they are the source of truth
for latency numbers.
"""
from __future__ import annotations

import json
import logging
import time
from pathlib import Path
from typing import Any

from agent.core.events import Event

logger = logging.getLogger(__name__)

_FLUSH_EVERY = 100


class Tracer:
    def __init__(self, session_id: str, directory: str | Path) -> None:
        self.session_id = session_id
        self.t0_ns = time.monotonic_ns()
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        self.path = directory / f"{time.strftime('%Y%m%d-%H%M%S')}_{session_id}.jsonl"
        self._fh = self.path.open("a", encoding="utf-8", buffering=1 << 16)
        self._pending = 0
        logger.info("[%s] Tracing to %s", session_id, self.path)

    def _write(self, record: dict[str, Any]) -> None:
        if self._fh.closed:
            return
        self._fh.write(json.dumps(record, default=str) + "\n")
        self._pending += 1
        if self._pending >= _FLUSH_EVERY:
            self.flush()

    def record(self, event: Event) -> None:
        data = event.to_dict()
        t_ns = data.pop("t_ns")
        data.pop("session_id", None)
        self._write({"t_ns": t_ns, "t_rel_ms": round((t_ns - self.t0_ns) / 1e6, 3),
                     "kind": "event", "name": event.name, **data})

    def mark(self, name: str, **data: Any) -> None:
        """Custom metric (e.g. stage durations) not represented by a bus event."""
        t_ns = time.monotonic_ns()
        self._write({"t_ns": t_ns, "t_rel_ms": round((t_ns - self.t0_ns) / 1e6, 3),
                     "kind": "mark", "name": name, **data})

    def flush(self) -> None:
        if not self._fh.closed:
            self._fh.flush()
        self._pending = 0

    def close(self) -> None:
        if not self._fh.closed:
            self.flush()
            self._fh.close()
            logger.info("[%s] Trace closed: %s", self.session_id, self.path)
