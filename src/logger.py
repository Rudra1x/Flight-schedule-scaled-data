# src/logger.py
import logging
import logging.handlers
import os
import sys
from datetime import datetime
import config


def setup_logger():
    os.makedirs(config.LOG_DIR, exist_ok=True)

    timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    log_file  = os.path.join(config.LOG_DIR, f"pipeline_{timestamp}.log")

    logger = logging.getLogger("TailAssignmentSolver")
    logger.setLevel(logging.DEBUG)

    if logger.handlers:
        return logger

    formatter = logging.Formatter(
        '%(asctime)s - %(levelname)s - %(module)s - %(message)s'
    )

    # ── File handler ──────────────────────────────────────────────────────
    # FIX: encoding='utf-8' so any Unicode character (arrows, Indian airport
    # codes with diacritics, etc.) is written safely regardless of the OS.
    # RotatingFileHandler caps each log at 10 MB and keeps the last 10 files,
    # preventing unbounded disk growth across hundreds of pipeline runs.
    f_handler = logging.handlers.RotatingFileHandler(
        log_file,
        maxBytes=10 * 1024 * 1024,   # 10 MB per file
        backupCount=10,
        encoding='utf-8',            # FIX: explicit UTF-8
    )
    f_handler.setLevel(logging.DEBUG)
    f_handler.setFormatter(formatter)

    # ── Console handler ───────────────────────────────────────────────────
    # FIX: reconfigure stdout to UTF-8 on Windows where the default console
    # codec (cp1252) would crash on any non-ASCII character in a log message.
    # reconfigure() is Python 3.7+ and is a no-op on Linux/macOS.
    if hasattr(sys.stdout, 'reconfigure'):
        try:
            sys.stdout.reconfigure(encoding='utf-8', errors='replace')
        except Exception:
            pass   # Already reconfigured or not supported

    c_handler = logging.StreamHandler(sys.stdout)
    c_handler.setLevel(logging.INFO)
    c_handler.setFormatter(formatter)

    logger.addHandler(f_handler)
    logger.addHandler(c_handler)

    return logger


log = setup_logger()