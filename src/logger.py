import logging
import os
from datetime import datetime

LOGS_DIR = "logs"
os.makedirs(LOGS_DIR, exist_ok=True)
LOG_FILE_NAME = f"log_{datetime.now().strftime('%Y-%m-%d_%H-%M-%S')}.log"
LOG_FILE_PATH = os.path.join(LOGS_DIR, LOG_FILE_NAME)
_DEFAULT_FORMAT = "%(asctime)s - %(levelname)s - %(message)s"


def get_logger(name: str) -> logging.Logger:
    logger = logging.getLogger(name)
    if not logger.handlers:
        logger.setLevel(logging.INFO)
        formatter = logging.Formatter(_DEFAULT_FORMAT)
        # try adding a file handler, but don't fail import if file creation fails
        try:
            fh = logging.FileHandler(LOG_FILE_PATH)
            fh.setFormatter(formatter)
            logger.addHandler(fh)
        except Exception:
            # fallback: continue with stream handler only
            pass
        sh = logging.StreamHandler()
        sh.setFormatter(formatter)
        logger.addHandler(sh)
    return logger

