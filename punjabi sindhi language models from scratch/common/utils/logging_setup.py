"""
Logging helper — matches the Phase 1 scripts' INFO/timestamped console style.
=============================================================================
Usage:
    from common.utils.logging_setup import get_logger
    logger = get_logger(__name__)
    logger.info("starting run")
"""

import logging
import sys


def get_logger(name: str) -> logging.Logger:
    """
    Return a module-level logger configured with the same INFO-level,
    timestamped `StreamHandler` format used throughout the Phase 1 scripts
    (see e.g. punjabi/data/split_data.py), so Phase 2 console output reads
    consistently with the rest of the project.

    Args:
        name: Usually `__name__` of the calling module.

    Returns:
        A configured `logging.Logger`. Safe to call repeatedly for the same
        name — handlers are only attached once.
    """
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler(sys.stdout)
        handler.setFormatter(
            logging.Formatter("%(asctime)s [%(levelname)s] %(message)s")
        )
        logger.addHandler(handler)
        logger.setLevel(logging.INFO)
        logger.propagate = False
    return logger
