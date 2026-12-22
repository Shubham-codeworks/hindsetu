import sys
from dataclasses import dataclass
from pathlib import Path

import sacrebleu
import sentencepiece as spm
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from src.components.data_loader import BOS_IDX, EOS_IDX, PAD_IDX, NMTDataLoader
from src.exception import CustomException
from src.logger import get_logger
from src.models.transformer import HindSetuTransformer, TransformerConfig
from src.utils import load_config

logger = get_logger(__name__)


@dataclass
class ModelTrainerConfig:
    checkpoint_dir: Path = Path("artifacts/checkpoints")
    spm_model_path: Path = Path("artifacts/tokenizer/hindsetu_spm.model")
    epochs: int = 15
    lr: float = 5e-4
    warmup_steps: int = 1000
    label_smoothing: float = 0.1
    grad_clip: float = 1.0
    beam_width: int = 4
    length_penalty: float = 0.6
    max_decode_len: int = 128

    @classmethod
    def from_yaml(
        cls, config_path: str | Path = "config/config.yaml"
    ) -> "ModelTrainerConfig":
        cfg = load_config(config_path)
        return cls(
            checkpoint_dir=Path(cfg["paths"]["checkpoint_dir"]),
            spm_model_path=Path(cfg["paths"]["spm_model_path"]),
            epochs=cfg["training"]["epochs"],
            lr=cfg["training"]["lr"],
            warmup_steps=cfg["training"]["warmup_steps"],
            label_smoothing=cfg["training"]["label_smoothing"],
            grad_clip=cfg["training"]["grad_clip"],
            beam_width=cfg["inference"]["beam_width"],
            length_penalty=cfg["inference"]["length_penalty"],
            max_decode_len=cfg["inference"]["max_decode_len"],
        )


class ModelTrainer:
    def __init__(self, config: ModelTrainerConfig | None = None):
        self.config = config or ModelTrainerConfig.from_yaml()
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.use_amp = self.device.type == "cuda"
        logger.info(f"Trainer initialized on device: {self.device} (AMP enabled: {self.use_amp})")

    def _decode_ids(self, ids: list[int], sp: spm.SentencePieceProcessor) -> str:
        clean_ids = []
        for idx in ids:
            if idx == EOS_IDX:
                break
            if idx not in (PAD_IDX, BOS_IDX):
                clean_ids.append(idx)
        return sp.decode(clean_ids)

    @torch.no_grad()
    def evaluate_validation(
        self,
        model: HindSetuTransformer,
        val_loader: DataLoader,
        criterion: nn.Module,
        sp: spm.SentencePieceProcessor,
    ) -> tuple[float, float]:
        """Computes validation loss and fast greedy-decoded BLEU score."""
        model.eval()
        total_loss = 0.0
        hypotheses: list[str] = []
        references: list[str] = []

        for batch in val_loader:
            src = batch["src"].to(self.device)
            tgt = batch["tgt"].to(self.device)

            tgt_input = tgt[:, :-1]
            tgt_expected = tgt[:, 1:]

            with torch.amp.autocast(device_type=self.device.type, enabled=self.use_amp):
                logits = model(src, tgt_input)
                loss = criterion(logits.reshape(-1, logits.size(-1)), tgt_expected.reshape(-1))

            total_loss += loss.item()

            # Greedy decoding for fast validation BLEU
            pred_ids = model.greedy_decode(src, max_len=self.config.max_decode_len)
            for pred_seq, ref_seq in zip(pred_ids.tolist(), tgt.tolist()):
                hypotheses.append(self._decode_ids(pred_seq, sp))
                references.append(self._decode_ids(ref_seq, sp))

        avg_loss = total_loss / max(1, len(val_loader))
        bleu = sacrebleu.corpus_bleu(hypotheses, [references]).score
        return avg_loss, bleu

    @torch.no_grad()
    def evaluate_test_beam_search(
        self,
        model: HindSetuTransformer,
        test_loader: DataLoader,
        sp: spm.SentencePieceProcessor,
    ) -> float:
        """Evaluates final test BLEU using Beam Search with length penalty."""
        logger.info(
            f"Running final test evaluation with Beam Search "
            f"(beam_width={self.config.beam_width}, length_penalty={self.config.length_penalty})..."
        )
        model.eval()
        hypotheses: list[str] = []
        references: list[str] = []

        for batch in test_loader:
            src = batch["src"].to(self.device)
            tgt = batch["tgt"]

            for i in range(src.size(0)):
                src_single = src[i : i + 1]
                best_ids = model.beam_search_decode(
                    src_single,
                    beam_width=self.config.beam_width,
                    length_penalty=self.config.length_penalty,
                    max_len=self.config.max_decode_len,
                )
                hypotheses.append(self._decode_ids(best_ids, sp))
                references.append(self._decode_ids(tgt[i].tolist(), sp))

        bleu = sacrebleu.corpus_bleu(hypotheses, [references]).score
        logger.info(f"Final Test BLEU (Beam Search): {bleu:.2f}")
        return bleu

    def initiate_model_training(
        self,
        train_loader: DataLoader,
        val_loader: DataLoader,
        test_loader: DataLoader,
        vocab_size: int,
        model_config: TransformerConfig | None = None,
    ) -> Path:
        logger.info("=== Starting Model Training ===")
        try:
            sp = spm.SentencePieceProcessor()
            sp.load(str(self.config.spm_model_path))

            if model_config is None:
                cfg = TransformerConfig.from_yaml()
                cfg.vocab_size = vocab_size
            else:
                cfg = model_config

            model = HindSetuTransformer(cfg).to(self.device)

            total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
            logger.info(f"Initialized HindSetuTransformer with {total_params:,} trainable parameters.")

            self.config.checkpoint_dir.mkdir(parents=True, exist_ok=True)
            best_model_path = self.config.checkpoint_dir / "best_hindsetu_transformer.pt"

            start_epoch = 1
            best_val_bleu = -1.0
            is_resuming = False

            # Auto-resume from existing checkpoint if found
            if best_model_path.exists():
                logger.info(f"Found existing checkpoint at {best_model_path}. Resuming training...")
                ckpt = torch.load(best_model_path, map_location=self.device, weights_only=False)
                model.load_state_dict(ckpt["model_state_dict"])
                start_epoch = ckpt.get("epoch", 0) + 1
                best_val_bleu = ckpt.get("val_bleu", -1.0)
                is_resuming = True
                logger.info(
                    f"Resuming from Epoch {start_epoch} (previous best Val BLEU: {best_val_bleu:.2f})"
                )

            criterion = nn.CrossEntropyLoss(
                ignore_index=PAD_IDX, label_smoothing=self.config.label_smoothing
            )
            optimizer = torch.optim.AdamW(
                model.parameters(), lr=self.config.lr, betas=(0.9, 0.98), eps=1e-9
            )

            # Configure OneCycleLR for remaining epochs
            remaining_epochs = max(1, self.config.epochs - start_epoch + 1)
            total_steps = max(1, len(train_loader) * remaining_epochs)
            max_lr = self.config.lr * 0.5 if is_resuming else self.config.lr
            pct_start = 0.05 if is_resuming else min(0.1, self.config.warmup_steps / total_steps)

            scheduler = torch.optim.lr_scheduler.OneCycleLR(
                optimizer,
                max_lr=max_lr,
                total_steps=total_steps,
                pct_start=pct_start,
            )
            scaler = torch.amp.GradScaler(device=self.device.type, enabled=self.use_amp)

            for epoch in range(start_epoch, self.config.epochs + 1):
                model.train()
                running_loss = 0.0

                for step, batch in enumerate(train_loader, start=1):
                    src = batch["src"].to(self.device)
                    tgt = batch["tgt"].to(self.device)

                    # Teacher forcing inputs (<bos> ... w_{n-1}) and targets (w_1 ... <eos>)
                    tgt_input = tgt[:, :-1]
                    tgt_expected = tgt[:, 1:]

                    optimizer.zero_grad(set_to_none=True)

                    with torch.amp.autocast(device_type=self.device.type, enabled=self.use_amp):
                        logits = model(src, tgt_input)
                        loss = criterion(
                            logits.reshape(-1, logits.size(-1)), tgt_expected.reshape(-1)
                        )

                    scaler.scale(loss).backward()
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), self.config.grad_clip)
                    scaler.step(optimizer)
                    scaler.update()
                    scheduler.step()

                    running_loss += loss.item()

                    if step % 100 == 0 or step == len(train_loader):
                        logger.info(
                            f"Epoch [{epoch}/{self.config.epochs}] | "
                            f"Step [{step}/{len(train_loader)}] | "
                            f"Train Loss: {running_loss / step:.4f}"
                        )

                # Validation after each epoch (Greedy BLEU)
                val_loss, val_bleu = self.evaluate_validation(model, val_loader, criterion, sp)
                logger.info(
                    f"==> Epoch {epoch} Summary | Val Loss: {val_loss:.4f} | "
                    f"Val Greedy BLEU: {val_bleu:.2f}"
                )

                if val_bleu > best_val_bleu:
                    best_val_bleu = val_bleu
                    torch.save(
                        {
                            "epoch": epoch,
                            "model_state_dict": model.state_dict(),
                            "model_config": cfg,
                            "val_bleu": val_bleu,
                        },
                        best_model_path,
                    )
                    logger.info(f"New best model saved! (Val BLEU: {best_val_bleu:.2f})")

            # Load best checkpoint and run final Beam Search evaluation on test set
            checkpoint = torch.load(best_model_path, map_location=self.device, weights_only=False)
            model.load_state_dict(checkpoint["model_state_dict"])
            self.evaluate_test_beam_search(model, test_loader, sp)

            return best_model_path

        except Exception as e:
            raise CustomException(e, sys)



if __name__ == "__main__":
    loader = NMTDataLoader()
    train_loader, val_loader, test_loader, vocab_size = loader.get_data_loaders()

    trainer = ModelTrainer()
    trainer.initiate_model_training(
        train_loader=train_loader,
        val_loader=val_loader,
        test_loader=test_loader,
        vocab_size=vocab_size,
    )
