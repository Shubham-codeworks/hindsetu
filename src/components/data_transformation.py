import sys
import unicodedata
from dataclasses import dataclass
from pathlib import Path

from datasets import DatasetDict, load_from_disk
from indicnlp.normalize.indic_normalize import IndicNormalizerFactory

from src.exception import CustomException
from src.logger import get_logger
from src.utils import load_config

logger = get_logger(__name__)


@dataclass
class DataTransformationConfig:
    raw_data_dir: Path = Path("src/data/raw")
    processed_data_dir: Path = Path("src/data/processed")
    num_proc: int = 4
    max_eval_samples: int = 6000  # Max combined validation + test rows (3k each)
    eval_ratio: float = 0.1
    seed: int = 42

    @classmethod
    def from_yaml(
        cls, config_path: str | Path = "config/config.yaml"
    ) -> "DataTransformationConfig":
        cfg = load_config(config_path)
        return cls(
            raw_data_dir=Path(cfg["paths"]["raw_data_dir"]),
            processed_data_dir=Path(cfg["paths"]["processed_data_dir"]),
            num_proc=cfg["data_transformation"]["num_proc"],
            max_eval_samples=cfg["data_transformation"]["max_eval_samples"],
            eval_ratio=cfg["data_transformation"]["eval_ratio"],
            seed=cfg["data_transformation"]["seed"],
        )


class DataTransformation:
    def __init__(self, config: DataTransformationConfig | None = None):
        self.config = config or DataTransformationConfig.from_yaml()
        factory = IndicNormalizerFactory()
        self.hi_normalizer = factory.get_normalizer("hi", remove_nuktas=False)

    def clean_en(self, text: str) -> str:
        if not text:
            return ""
        text = unicodedata.normalize("NFKC", text)
        return " ".join(text.split())

    def clean_hi(self, text: str) -> str:
        if not text:
            return ""
        text = unicodedata.normalize("NFC", text)
        text = self.hi_normalizer.normalize(text)
        return " ".join(text.split())

    def normalize_batch(self, batch: dict) -> dict:
        batch["src"] = [self.clean_en(t) for t in batch["src"]]
        batch["tgt"] = [self.clean_hi(t) for t in batch["tgt"]]
        return batch

    def initiate_data_transformation(self, raw_data_dir: Path | None = None) -> Path:
        logger.info("=== Starting Data Transformation ===")
        input_dir = raw_data_dir or self.config.raw_data_dir

        try:
            logger.info(f"Loading raw dataset from: {input_dir}")
            raw_ds = load_from_disk(str(input_dir))

            if isinstance(raw_ds, DatasetDict):
                raw_ds = raw_ds["train"]

            initial_count = len(raw_ds)
            logger.info(f"Loaded {initial_count} raw rows.")

            # Cleaning and normalization
            logger.info("Running Unicode & Indic normalization...")
            cleaned_ds = raw_ds.map(
                self.normalize_batch,
                batched=True,
                num_proc=self.config.num_proc,
            )
            cleaned_ds = cleaned_ds.filter(
                lambda x: len(x["src"]) > 0 and len(x["tgt"]) > 0,
                num_proc=self.config.num_proc,
            )
            logger.info(f"Rows remaining after empty-string filtering: {len(cleaned_ds)}")

            # Deduplication (kept single-process so seen_src is shared)
            logger.info("Running post-normalization deduplication on 'src'...")
            seen_src = set()

            def is_unique(example: dict) -> bool:
                src = example["src"]
                if src in seen_src:
                    return False
                seen_src.add(src)
                return True

            dedup_ds = cleaned_ds.filter(is_unique)
            logger.info(
                f"Deduplication complete: {initial_count} -> {len(dedup_ds)} rows "
                f"({initial_count - len(dedup_ds)} removed)."
            )

            # Train / Val / Test Splitting
            eval_size = min(
                self.config.max_eval_samples,
                int(len(dedup_ds) * self.config.eval_ratio),
            )
            logger.info(f"Splitting dataset (total eval/test rows = {eval_size})...")

            train_testvalid = dedup_ds.train_test_split(
                test_size=eval_size, seed=self.config.seed
            )
            test_valid = train_testvalid["test"].train_test_split(
                test_size=0.5, seed=self.config.seed
            )

            final_splits = DatasetDict({
                "train": train_testvalid["train"],
                "validation": test_valid["train"],
                "test": test_valid["test"],
            })

            logger.info(
                f"Split sizes -> Train: {len(final_splits['train'])}, "
                f"Validation: {len(final_splits['validation'])}, "
                f"Test: {len(final_splits['test'])}"
            )

            # Save processed dataset
            self.config.processed_data_dir.mkdir(parents=True, exist_ok=True)
            final_splits.save_to_disk(str(self.config.processed_data_dir))
            logger.info(f"Saved processed splits to: {self.config.processed_data_dir}")

            return self.config.processed_data_dir

        except Exception as e:
            raise CustomException(e, sys)


if __name__ == "__main__":
    transformation = DataTransformation()
    transformation.initiate_data_transformation()
