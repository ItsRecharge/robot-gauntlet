from __future__ import annotations

import logging
from logging.handlers import RotatingFileHandler
from pathlib import Path

ROOT_LOGGER_NAME = "gauntlet"
_LOG_FORMAT = "%(asctime)s %(levelname)-7s %(name)s: %(message)s"


def get_logger(name: str) -> logging.Logger:
    return logging.getLogger(name)



def _coerce_level(level: int | str) -> int:
    if isinstance(level, int):
        return level
    n = logging.getLevelName(str(level).upper())
    return n if isinstance(n, int) else logging.INFO


def configure_logging(
    level: int | str = "INFO",
    logfile: str | Path | None = None,
    *,
    force: bool = False,
) -> logging.Logger:
    logger = logging.getLogger(ROOT_LOGGER_NAME)
    lvl = _coerce_level(level)
    logger.setLevel(lvl)

    if logger.handlers and not force:  # dont stack handlers on re-run
        for handler in logger.handlers:
            handler.setLevel(lvl)
        return logger

    for handler in list(logger.handlers):
        logger.removeHandler(handler)
        handler.close()

    fmtr = logging.Formatter(_LOG_FORMAT)


    console = logging.StreamHandler()
    console.setLevel(lvl)
    console.setFormatter(fmtr)
    logger.addHandler(console)


    if logfile is not None:
        path = Path(logfile)
        path.parent.mkdir(parents=True, exist_ok=True)
        file_handler = RotatingFileHandler(
            path, maxBytes=1_000_000, backupCount=3, encoding="utf-8"  # 1mb x3 is plenty
        )
        file_handler.setLevel(lvl)
        file_handler.setFormatter(fmtr)
        logger.addHandler(file_handler)

    return logger
