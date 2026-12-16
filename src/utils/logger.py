# Copyright (c) 2026 Zachary Dakota Hulse. All rights reserved.
"""Local logging with a mandatory secret-redaction boundary."""
import logging
import sys
from logging.handlers import RotatingFileHandler
from src.config import Config
from src.heavenzfire_privacy import redact

class PrivacyRedactionFilter(logging.Filter):
    """Redact structured secrets and suppress exception payloads before sinks."""
    def filter(self, record):
        try:
            record.msg = redact(record.getMessage())
        except Exception:
            record.msg = "[REDACTED: log message could not be safely rendered]"
        record.args = ()
        record.exc_info = None
        record.exc_text = None
        return True

def setup_logger(name):
    """Set up a local-only logger with redaction on every output handler."""
    logger = logging.getLogger(name)
    logger.setLevel(getattr(logging, Config.LOG_LEVEL, logging.INFO))
    if getattr(logger, "_heavenzfire_privacy_configured", False):
        return logger

    formatter = logging.Formatter(
        "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
    )
    file_handler = RotatingFileHandler(
        Config.LOG_FILE, maxBytes=10485760, backupCount=5
    )
    console_handler = logging.StreamHandler(sys.stdout)
    file_handler.setFormatter(formatter)
    console_handler.setFormatter(formatter)
    file_handler.addFilter(PrivacyRedactionFilter())
    console_handler.addFilter(PrivacyRedactionFilter())
    logger.addHandler(file_handler)
    logger.addHandler(console_handler)
    logger._heavenzfire_privacy_configured = True
    return logger

logger = setup_logger("entangled_system")
