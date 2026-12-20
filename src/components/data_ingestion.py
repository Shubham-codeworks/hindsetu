import sys
from dataclasses import dataclass
from pathlib import Path
from datasets import Dataset, load_dataset

from src.exception import CustomException
from src.logger import get_logger
from src.utils import load_config

logger = get_logger(__name__)


@dataclass
class DataIngestionConfig:
    raw_data_dir: Path = Path("src/data/raw")
    dataset_name: str = "ai4bharat/samanantar"
    lang_config: str = "hi"
    num_samples: int = 50000

    @classmethod
    def from_yaml(
        cls, config_path: str | Path = "config/config.yaml"
    ) -> "DataIngestionConfig":
        cfg = load_config(config_path)
        return cls(
            raw_data_dir=Path(cfg["paths"]["raw_data_dir"]),
            dataset_name=cfg["data_ingestion"]["dataset_name"],
            lang_config=cfg["data_ingestion"]["lang_config"],
            num_samples=cfg["data_ingestion"]["num_samples"],
        )


class DataIngestion:
    def __init__(self, config: DataIngestionConfig | None = None):
        self.config = config or DataIngestionConfig.from_yaml()

    def initiate_data_ingestion(self) -> Path:
        logger.info("=== Starting Data Ingestion ===")
        try:
            logger.info(
                f"Streaming {self.config.num_samples} samples from "
                f"'{self.config.dataset_name}' (config='{self.config.lang_config}')..."
            )
            streamed_ds = load_dataset(
                path=self.config.dataset_name,
                name=self.config.lang_config,
                split="train",
                streaming=True,
            )

            raw_ds = Dataset.from_list(list(streamed_ds.take(self.config.num_samples)))
            logger.info(f"Successfully fetched {len(raw_ds)} samples.")
            logger.info(f"Sample row: {raw_ds[0]}")

            self.config.raw_data_dir.parent.mkdir(parents=True, exist_ok=True)
            raw_ds.save_to_disk(dataset_path=str(self.config.raw_data_dir))
            logger.info(f"Raw dataset saved to disk at: {self.config.raw_data_dir}")

            return self.config.raw_data_dir

        except Exception as e:
            raise CustomException(e, sys)


if __name__ == "__main__":
    ingestion = DataIngestion()
    ingestion.initiate_data_ingestion()
