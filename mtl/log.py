"""Logging setup shared by the training scripts (to stdout, flushed per line)."""

import logging
import sys

FORMAT = "%(asctime)s - %(levelname)s - %(message)s"
DATEFMT = "%Y-%m-%d %H:%M:%S"


def setup(level="INFO"):
    """Configure root logging to stdout. Safe to call more than once."""
    if isinstance(level, str):
        level = getattr(logging, level.upper(), logging.INFO)
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(logging.Formatter(FORMAT, datefmt=DATEFMT))
    root = logging.getLogger()
    root.handlers.clear()  # replace any handler a library installed on import
    root.addHandler(handler)
    root.setLevel(level)
    return root


def get_logger(name):
    """Module-level logger; call `setup()` once in main() to give it a handler."""
    return logging.getLogger(name)


def add_log_level_argument(parser):
    """Add the standard --log-level flag to an argparse parser."""
    parser.add_argument(
        "--log-level",
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        help="logging verbosity (default: INFO)",
    )
    return parser


__all__ = ["FORMAT", "add_log_level_argument", "get_logger", "setup"]
