"""Centralised logging configuration for the FX Strategy Engine.

Import and use via:
    from core.logging_config import get_logger
    logger = get_logger(__name__)
"""

import logging
import sys
from typing import Optional

# Keep a single formatter instance
_FORMATTER = logging.Formatter(
    fmt="%(asctime)s | %(levelname)-8s | %(name)-30s | %(message)s",
    datefmt="%H:%M:%S",
)

# Track whether we've already configured the root handler
_configured = False

# Noisy third-party libraries to suppress
_NOISY_LOGGERS = ["httpx", "httpcore", "urllib3", "langchain", "langsmith"]


def setup_logging(level: int = logging.INFO) -> None:
    """Configure root logger with a stdout stream handler.

    Safe to call multiple times — subsequent calls are no-ops.
    """
    global _configured
    if _configured:
        return

    root = logging.getLogger()
    root.setLevel(level)

    # Remove any existing handlers to avoid duplicates in notebooks/reloads
    for handler in root.handlers[:]:
        if isinstance(handler, logging.StreamHandler):
            root.removeHandler(handler)

    handler = logging.StreamHandler(sys.stdout)
    handler.setLevel(level)
    handler.setFormatter(_FORMATTER)
    root.addHandler(handler)

    # Suppress noisy third-party loggers
    for name in _NOISY_LOGGERS:
        logging.getLogger(name).setLevel(logging.WARNING)

    _configured = True
    logging.getLogger(__name__).info("Logging configured at level %s", logging.getLevelName(level))


def get_logger(name: Optional[str] = None) -> logging.Logger:
    """Return a logger instance.  Auto-configures on first use."""
    setup_logging()
    return logging.getLogger(name)
