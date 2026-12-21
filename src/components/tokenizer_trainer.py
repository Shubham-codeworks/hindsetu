import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path

import sentencepiece as spm
from datasets import load_from_disk

from src.exception import CustomException
from src.logger import get_logger
from src.utils import load_config

logger = get_logger(__name__)


@dataclass
class TokenizerConfig:
    processed_data_dir: Path = Path("src/data/processed")
    artifacts_dir: Path = Path("artifacts/tokenizer")
    model_prefix: str = "hindsetu_spm"
    vocab_size: int = 16000
    model_type: str = "unigram"
    character_coverage: float = 0.9995  # High coverage for Devanagari + Latin

    @classmethod
    def from_yaml(
        cls, config_path: str | Path = "config/config.yaml"
    ) -> "TokenizerConfig":
        cfg = load_config(config_path)
        return cls(
            processed_data_dir=Path(cfg["paths"]["processed_data_dir"]),
            artifacts_dir=Path(cfg["paths"]["tokenizer_dir"]),
            model_prefix=cfg["tokenizer"]["model_prefix"],
            vocab_size=cfg["tokenizer"]["vocab_size"],
            model_type=cfg["tokenizer"]["model_type"],
            character_coverage=cfg["tokenizer"]["character_coverage"],
        )


class TokenizerTrainer:
    def __init__(self, config: TokenizerConfig | None = None):
        self.config = config or TokenizerConfig.from_yaml()

    def initiate_tokenizer_training(self, processed_data_dir: Path | None = None) -> Path:
        logger.info("=== Starting SentencePiece Tokenizer Training ===")
        data_dir = processed_data_dir or self.config.processed_data_dir

        try:
            logger.info(f"Loading processed dataset from: {data_dir}")
            splits = load_from_disk(str(data_dir))
            train_ds = splits["train"]

            self.config.artifacts_dir.mkdir(parents=True, exist_ok=True)
            model_prefix_path = self.config.artifacts_dir / self.config.model_prefix

            # Writing train split sentences to a temporary UTF-8 text file for SentencePiece
            with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", delete=False, suffix=".txt") as tmp_file:
                tmp_path = Path(tmp_file.name)
                logger.info(f"Writing {len(train_ds)} train pairs to temporary corpus file...")
                for row in train_ds:
                    tmp_file.write(row["src"] + "\n")
                    tmp_file.write(row["tgt"] + "\n")

            logger.info(
                f"Training SentencePiece ({self.config.model_type}, vocab_size={self.config.vocab_size})..."
            )
            spm.SentencePieceTrainer.train(
                input=str(tmp_path),
                model_prefix=str(model_prefix_path),
                vocab_size=self.config.vocab_size,
                model_type=self.config.model_type,
                character_coverage=self.config.character_coverage,
                pad_id=0,
                unk_id=1,
                bos_id=2,
                eos_id=3,
                pad_piece="<pad>",
                unk_piece="<unk>",
                bos_piece="<bos>",
                eos_piece="<eos>",
                user_defined_symbols=[],
            )

            # Clean up temporary file
            tmp_path.unlink(missing_ok=True)

            spm_model_path = Path(f"{model_prefix_path}.model")
            logger.info(f"Tokenizer saved successfully at: {spm_model_path}")
            return spm_model_path

        except Exception as e:
            raise CustomException(e, sys)


if __name__ == "__main__":
    tokenizer = TokenizerTrainer()
    tokenizer.initiate_tokenizer_training()