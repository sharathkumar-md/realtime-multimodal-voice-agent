"""Central logging configuration shared by the agent, benchmarks and spikes.

Usage:
    from agent.core.logging_setup import setup_logging
    setup_logging("spike")            # once, at program entry
    logger = logging.getLogger(__name__)  # in every module
"""
from __future__ import annotations

import logging
import logging.handlers
import os
from pathlib import Path

LOG_FORMAT = "%(asctime)s.%(msecs)03d | %(levelname)-7s | %(name)-28s | %(message)s"
DATE_FORMAT = "%H:%M:%S"
LOG_DIR = Path(__file__).resolve().parents[2] / "logs"

# Third-party libraries that are chatty at INFO/DEBUG.
_NOISY_LOGGERS = ("httpx", "httpcore", "urllib3", "huggingface_hub", "filelock", "faster_whisper", "phonemizer")


def setup_logging(app_name: str, level: str | None = None) -> logging.Logger:
    """Configure root logging to console + rotating file `logs/<app_name>.log`.

    Level comes from the argument, else the LOG_LEVEL env var, else INFO.
    Safe to call more than once (handlers are replaced, not duplicated).
    """
    level_name = (level or os.getenv("LOG_LEVEL", "INFO")).upper()
    LOG_DIR.mkdir(parents=True, exist_ok=True)

    formatter = logging.Formatter(LOG_FORMAT, DATE_FORMAT)

    console = logging.StreamHandler()
    console.setFormatter(formatter)

    file_handler = logging.handlers.RotatingFileHandler(
        LOG_DIR / f"{app_name}.log", maxBytes=5 * 1024 * 1024, backupCount=3, encoding="utf-8"
    )
    file_handler.setFormatter(formatter)

    root = logging.getLogger()
    root.handlers.clear()
    root.setLevel(level_name)
    root.addHandler(console)
    root.addHandler(file_handler)

    for name in _NOISY_LOGGERS:
        logging.getLogger(name).setLevel(logging.WARNING)

    logger = logging.getLogger(app_name)
    logger.info("Logging initialised (level=%s, file=%s)", level_name, file_handler.baseFilename)
    return logger
