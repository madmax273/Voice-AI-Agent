"""Logging setup: a readable log file per session, and a terminal view you can switch.

Files (in the `logs/` folder, next to main.py):
  - session_<date>_<time>.log  one file per run, kept forever
  - latest.log                 always the current run (overwritten each start)

LOG_MODE in .env chooses what the terminal shows and what goes to the file:

  debug    terminal: everything (DEBUG and up)   file: everything
  dev      terminal: warnings and errors only    file: everything
  serving  terminal: warnings and errors only    file: INFO and up (less noise)
"""
import logging
import os
from datetime import datetime

LOG_DIR = "logs"
FILE_FORMAT = "%(asctime)s | %(levelname)-7s | %(name)-12s | %(message)s"
FILE_DATE_FORMAT = "%Y-%m-%d %H:%M:%S"
CONSOLE_FORMAT = "%(message)s"

# mode -> (terminal level, file level)
MODES = {
    "debug": (logging.DEBUG, logging.DEBUG),
    "dev": (logging.WARNING, logging.DEBUG),
    "serving": (logging.WARNING, logging.INFO),
}
DEFAULT_MODE = "debug"


def setup_logging(log_dir: str = LOG_DIR, mode: str | None = None) -> str:
    """Start logging for this session. Returns the path of the session log file."""
    mode = (mode or os.getenv("LOG_MODE") or DEFAULT_MODE).strip().lower()
    if mode not in MODES:
        raise ValueError(f"LOG_MODE must be one of {', '.join(MODES)}, not {mode!r}")
    console_level, file_level = MODES[mode]

    os.makedirs(log_dir, exist_ok=True)
    path = os.path.join(log_dir, f"session_{datetime.now():%Y-%m-%d_%H-%M-%S}.log")
    latest = os.path.join(log_dir, "latest.log")

    formatter = logging.Formatter(FILE_FORMAT, datefmt=FILE_DATE_FORMAT)
    session_handler = logging.FileHandler(path, encoding="utf-8")
    latest_handler = logging.FileHandler(latest, mode="w", encoding="utf-8")
    for handler in (session_handler, latest_handler):
        handler.setLevel(file_level)
        handler.setFormatter(formatter)

    console_handler = logging.StreamHandler()
    console_handler.setLevel(console_level)
    console_handler.setFormatter(logging.Formatter(CONSOLE_FORMAT))

    root = logging.getLogger()
    for old in root.handlers[:]:  # avoid duplicate lines if setup runs twice
        old.close()
        root.removeHandler(old)
    root.setLevel(logging.DEBUG)
    root.addHandler(session_handler)
    root.addHandler(latest_handler)
    root.addHandler(console_handler)

    # Keep library chatter out of the log so the useful lines stay readable.
    for noisy in ("httpx", "httpcore", "urllib3", "groq", "fastembed", "edge_tts", "asyncio"):
        logging.getLogger(noisy).setLevel(logging.WARNING)

    logging.getLogger("main").info("=== Session started (LOG_MODE=%s), log file: %s ===", mode, path)
    return path
