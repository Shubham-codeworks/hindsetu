import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Tuple

import sentencepiece as spm
import torch
from datasets import Dataset, load_from_disk
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader, Dataset as TorchDataset

from src.exception import CustomException
from src.logger import get_logger
from src.utils import load_config

logger = get_logger(__name__)

PAD_IDX = 0
UNK_IDX = 1
BOS_IDX = 2
EOS_IDX = 3


@dataclass
class DataLoaderConfig:
    processed_data_dir: Path = Path("src/data/processed")
    spm_model_path: Path = Path("artifacts/tokenizer/hindsetu_spm.model")
    batch_size: int = 64
    max_seq_len: int = 128
    num_workers: int = 0  # To avoid multiprocessing spawn issues

    @classmethod
    def from_yaml(
        cls, config_path: str | Path = "config/config.yaml"
    ) -> "DataLoaderConfig":
        cfg = load_config(config_path)
        return cls(
            processed_data_dir=Path(cfg["paths"]["processed_data_dir"]),
            spm_model_path=Path(cfg["paths"]["spm_model_path"]),
            batch_size=cfg["data_loader"]["batch_size"],
            max_seq_len=cfg["data_loader"]["max_seq_len"],
            num_workers=cfg["data_loader"]["num_workers"],
        )


class NMTDataset(TorchDataset):
    def __init__(self, hf_dataset: Dataset, sp_processor: spm.SentencePieceProcessor, max_len: int):
        self.dataset = hf_dataset
        self.sp = sp_processor
        self.max_len = max_len

    def __len__(self) -> int:
        return len(self.dataset)

    def _encode(self, text: str) -> torch.Tensor:
        # Reserve 2 slots for <bos> and <eos>
        token_ids = self.sp.encode(text, out_type=int)[: self.max_len - 2]
        ids = [BOS_IDX] + token_ids + [EOS_IDX]
        return torch.tensor(ids, dtype=torch.long)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        row = self.dataset[idx]
        src_tensor = self._encode(row["src"])
        tgt_tensor = self._encode(row["tgt"])
        return src_tensor, tgt_tensor


def collate_fn(batch: list[Tuple[torch.Tensor, torch.Tensor]]) -> dict[str, torch.Tensor]:
    """Pads variable-length sequences in a batch to the batch's max length."""
    src_batch, tgt_batch = zip(*batch)

    # Shape: (batch_size, max_batch_len)
    src_padded = pad_sequence(src_batch, batch_first=True, padding_value=PAD_IDX)
    tgt_padded = pad_sequence(tgt_batch, batch_first=True, padding_value=PAD_IDX)

    return {
        "src": src_padded,
        "tgt": tgt_padded,
    }


class NMTDataLoader:
    def __init__(self, config: DataLoaderConfig | None = None):
        self.config = config or DataLoaderConfig.from_yaml()

    def get_data_loaders(
        self,
        processed_data_dir: Path | None = None,
        spm_model_path: Path | None = None,
    ) -> Tuple[DataLoader, DataLoader, DataLoader, int]:
        logger.info("=== Building PyTorch DataLoaders ===")
        data_dir = processed_data_dir or self.config.processed_data_dir
        model_path = spm_model_path or self.config.spm_model_path

        try:
            logger.info(f"Loading SentencePiece model from: {model_path}")
            sp = spm.SentencePieceProcessor()
            sp.load(str(model_path))
            vocab_size = sp.get_piece_size()
            logger.info(f"Loaded tokenizer with vocab_size={vocab_size}")

            logger.info(f"Loading processed splits from: {data_dir}")
            splits = load_from_disk(str(data_dir))

            train_ds = NMTDataset(splits["train"], sp, self.config.max_seq_len)
            val_ds = NMTDataset(splits["validation"], sp, self.config.max_seq_len)
            test_ds = NMTDataset(splits["test"], sp, self.config.max_seq_len)

            train_loader = DataLoader(
                train_ds,
                batch_size=self.config.batch_size,
                shuffle=True,
                collate_fn=collate_fn,
                num_workers=self.config.num_workers,
                pin_memory=torch.cuda.is_available(),
            )
            val_loader = DataLoader(
                val_ds,
                batch_size=self.config.batch_size,
                shuffle=False,
                collate_fn=collate_fn,
                num_workers=self.config.num_workers,
                pin_memory=torch.cuda.is_available(),
            )
            test_loader = DataLoader(
                test_ds,
                batch_size=self.config.batch_size,
                shuffle=False,
                collate_fn=collate_fn,
                num_workers=self.config.num_workers,
                pin_memory=torch.cuda.is_available(),
            )

            logger.info(
                f"DataLoaders ready | Train batches: {len(train_loader)}, "
                f"Val batches: {len(val_loader)}, Test batches: {len(test_loader)}"
            )
            return train_loader, val_loader, test_loader, vocab_size

        except Exception as e:
            raise CustomException(e, sys)


if __name__ == "__main__":
    data_loader = NMTDataLoader()
    train_loader, val_loader, test_loader, vocab_size = data_loader.get_data_loaders()
    sample_batch = next(iter(train_loader))
    logger.info(f"Sample batch shapes -> src: {sample_batch['src'].shape}, tgt: {sample_batch['tgt'].shape}")
