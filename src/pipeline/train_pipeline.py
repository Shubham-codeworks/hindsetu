import sys
from pathlib import Path

from src.components.data_ingestion import DataIngestion, DataIngestionConfig
from src.components.data_loader import DataLoaderConfig, NMTDataLoader
from src.components.data_transformation import DataTransformation, DataTransformationConfig
from src.components.model_trainer import ModelTrainer, ModelTrainerConfig
from src.components.tokenizer_trainer import TokenizerConfig, TokenizerTrainer
from src.exception import CustomException
from src.logger import get_logger
from src.models.transformer import TransformerConfig

logger = get_logger(__name__)


class TrainPipeline:
    def __init__(self, config_path: str | Path = "config/config.yaml"):
        self.config_path = Path(config_path)

    def run_pipeline(self) -> Path:
        try:
            logger.info(f"========== Starting HindSetu Pipeline ({self.config_path}) ==========")

            # 1. Data Ingestion
            raw_data_path = DataIngestion(
                DataIngestionConfig.from_yaml(self.config_path)
            ).initiate_data_ingestion()

            # 2. Data Transformation
            processed_data_path = DataTransformation(
                DataTransformationConfig.from_yaml(self.config_path)
            ).initiate_data_transformation(raw_data_path)

            # 3. SentencePiece Tokenizer Training
            spm_model_path = TokenizerTrainer(
                TokenizerConfig.from_yaml(self.config_path)
            ).initiate_tokenizer_training(processed_data_path)

            # 4. PyTorch DataLoaders
            train_loader, val_loader, test_loader, actual_vocab_size = NMTDataLoader(
                DataLoaderConfig.from_yaml(self.config_path)
            ).get_data_loaders(processed_data_path, spm_model_path)

            # 5. Model Training & Evaluation
            model_cfg = TransformerConfig.from_yaml(self.config_path)
            model_cfg.vocab_size = actual_vocab_size

            best_ckpt_path = ModelTrainer(
                ModelTrainerConfig.from_yaml(self.config_path)
            ).initiate_model_training(
                train_loader=train_loader,
                val_loader=val_loader,
                test_loader=test_loader,
                vocab_size=actual_vocab_size,
                model_config=model_cfg,
            )

            logger.info(f"========== Pipeline Complete! Best Checkpoint: {best_ckpt_path} ==========")
            return best_ckpt_path

        except Exception as e:
            raise CustomException(e, sys)


if __name__ == "__main__":
    train_pipeline = TrainPipeline()
    train_pipeline.run_pipeline()
