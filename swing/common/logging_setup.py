"""Logging for the swing module: console + rotating file under storage/logs."""
from __future__ import annotations

import logging
import logging.handlers

from swing.common.config import Config

_CONFIGURED = False


def setup_logging(cfg: Config, to_file: bool = True) -> None:
    """Configure the ``swing`` logger once per process."""
    global _CONFIGURED
    if _CONFIGURED:
        return
    logger = logging.getLogger("swing")
    logger.setLevel(cfg["logging"]["level"])
    fmt = logging.Formatter("%(asctime)s %(levelname)-7s %(name)s: %(message)s")
    console = logging.StreamHandler()
    console.setFormatter(fmt)
    logger.addHandler(console)
    if to_file:
        logs_dir = cfg.path("paths.logs_dir")
        logs_dir.mkdir(parents=True, exist_ok=True)
        fh = logging.handlers.RotatingFileHandler(
            logs_dir / "swing.log",
            maxBytes=int(cfg["logging"]["file_max_mb"]) * 1024 * 1024,
            backupCount=int(cfg["logging"]["file_backups"]),
            encoding="utf-8",
        )
        fh.setFormatter(fmt)
        logger.addHandler(fh)
    logger.propagate = False
    _CONFIGURED = True
