import sys
from pathlib import Path
import yaml
from src.exception import CustomException

def load_config(config_path: str | Path = "config/config.yaml") -> dict:
    try:
        with open(config_path, "r", encoding="utf-8") as f:
            return yaml.safe_load(f)
    except Exception as e:
        raise CustomException(e, sys)
