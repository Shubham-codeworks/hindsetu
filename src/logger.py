import logging
import sys
from datetime import datetime
from pathlib import Path

LOG_FILE = f"{datetime.now().strftime('%m_%d_%Y_%H_%M_%S')}.log"

logs_dir = Path.cwd() / "logs"
logs_dir.mkdir(parents=True, exist_ok=True)
LOG_FILE_PATH = logs_dir / LOG_FILE

logging.basicConfig(
    format="[ %(asctime)s ] %(lineno)d %(name)s - %(levelname)s - %(message)s",
    level=logging.INFO,
    handlers=[
        logging.FileHandler(LOG_FILE_PATH, encoding="utf-8"),
        logging.StreamHandler(sys.stdout),
    ],
)

def get_logger(name: str) -> logging.Logger:
    return logging.getLogger(name)

for noisy_logger in (
    "httpx",
    "htttpx2",
    "httpcore",
    "urllib3",
    "huggingface_hub",
    "datasets"
):
    logging.getLogger(noisy_logger).setLevel(logging.WARNING)