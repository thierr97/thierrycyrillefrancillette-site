"""
Centralised logging with Rich console output and file rotation.
"""
import logging
import logging.handlers
import os
from pathlib import Path

import colorlog
from rich.console import Console
from rich.logging import RichHandler

console = Console()

_loggers: dict[str, logging.Logger] = {}


def get_logger(name: str, level: str | None = None) -> logging.Logger:
    if name in _loggers:
        return _loggers[name]

    log_level = getattr(logging, (level or os.getenv("LOG_LEVEL", "INFO")).upper(), logging.INFO)

    logger = logging.getLogger(name)
    logger.setLevel(log_level)
    logger.propagate = False

    if not logger.handlers:
        # Rich console handler
        rich_handler = RichHandler(
            console=console,
            rich_tracebacks=True,
            markup=True,
            show_path=False,
        )
        rich_handler.setLevel(log_level)
        logger.addHandler(rich_handler)

        # File handler with rotation
        log_dir = Path("logs")
        log_dir.mkdir(exist_ok=True)
        log_file = log_dir / os.getenv("LOG_FILE", "bot.log")
        file_handler = logging.handlers.RotatingFileHandler(
            log_file, maxBytes=10 * 1024 * 1024, backupCount=5, encoding="utf-8"
        )
        file_handler.setLevel(logging.DEBUG)
        fmt = colorlog.ColoredFormatter(
            "%(asctime)s | %(levelname)-8s | %(name)-20s | %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
        file_handler.setFormatter(fmt)
        logger.addHandler(file_handler)

    _loggers[name] = logger
    return logger
