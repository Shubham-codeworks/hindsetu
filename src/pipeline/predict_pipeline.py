import re
import sys
import unicodedata
from dataclasses import dataclass
from pathlib import Path

import sentencepiece as spm
import torch

from src.components.data_loader import BOS_IDX, EOS_IDX, PAD_IDX
from src.exception import CustomException
from src.logger import get_logger
from src.models.transformer import HindSetuTransformer
from src.utils import load_config

logger = get_logger(__name__)


@dataclass
class PredictConfig:
    checkpoint_path: Path = Path("artifacts/checkpoints/best_hindsetu_transformer.pt")
    spm_model_path: Path = Path("artifacts/tokenizer/hindsetu_spm.model")
    beam_width: int = 4
    length_penalty: float = 0.6
    max_decode_len: int = 128

    @classmethod
    def from_yaml(
        cls, config_path: str | Path = "config/config.yaml"
    ) -> "PredictConfig":
        cfg = load_config(config_path)
        return cls(
            checkpoint_path=Path(cfg["paths"]["best_checkpoint_path"]),
            spm_model_path=Path(cfg["paths"]["spm_model_path"]),
            beam_width=cfg["inference"]["beam_width"],
            length_penalty=cfg["inference"]["length_penalty"],
            max_decode_len=cfg["inference"]["max_decode_len"],
        )


class PredictPipeline:
    def __init__(
        self,
        config: PredictConfig | None = None,
        config_path: str | Path = "config/config.yaml",
    ):
        self.config = config or PredictConfig.from_yaml(config_path)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.sp: spm.SentencePieceProcessor | None = None
        self.model: HindSetuTransformer | None = None
        self._load_artifacts()

    def _load_artifacts(self) -> None:
        try:
            if not self.config.spm_model_path.exists():
                raise FileNotFoundError(f"Tokenizer model not found at {self.config.spm_model_path}")
            if not self.config.checkpoint_path.exists():
                raise FileNotFoundError(f"Checkpoint not found at {self.config.checkpoint_path}")

            logger.info(f"Loading SentencePiece model from: {self.config.spm_model_path}")
            self.sp = spm.SentencePieceProcessor()
            self.sp.load(str(self.config.spm_model_path))

            logger.info(f"Loading model checkpoint from: {self.config.checkpoint_path} on {self.device}")
            checkpoint = torch.load(
                self.config.checkpoint_path, map_location=self.device, weights_only=False
            )
            model_config = checkpoint["model_config"]

            self.model = HindSetuTransformer(model_config).to(self.device)
            self.model.load_state_dict(checkpoint["model_state_dict"])
            self.model.eval()
            logger.info(
                f"Model loaded successfully (trained epoch: {checkpoint.get('epoch', 'N/A')}, "
                f"val BLEU: {checkpoint.get('val_bleu', 0.0):.2f})."
            )

        except Exception as e:
            raise CustomException(e, sys)

    def _preprocess_en(self, text: str) -> str:
        text = unicodedata.normalize("NFKC", text)
        return " ".join(text.split())

    def _decode_ids(self, ids: list[int]) -> str:
        clean_ids = []
        for idx in ids:
            if idx == EOS_IDX:
                break
            if idx not in (PAD_IDX, BOS_IDX):
                clean_ids.append(idx)
        return self.sp.decode(clean_ids)

    def _translate_single_sentence(self, clean_sentence: str, use_beam_search: bool = True) -> str:
        """Encodes and decodes a single normalized English sentence."""
        token_ids = self.sp.encode(clean_sentence, out_type=int)[: self.config.max_decode_len - 2]
        src_tensor = torch.tensor(
            [[BOS_IDX] + token_ids + [EOS_IDX]], dtype=torch.long, device=self.device
        )

        if use_beam_search:
            pred_ids = self.model.beam_search_decode(
                src_tensor,
                beam_width=self.config.beam_width,
                length_penalty=self.config.length_penalty,
                max_len=self.config.max_decode_len,
            )
        else:
            pred_ids = self.model.greedy_decode(
                src_tensor, max_len=self.config.max_decode_len
            )[0].tolist()

        return self._decode_ids(pred_ids)

    @torch.no_grad()
    def translate(self, text: str, use_beam_search: bool = True) -> str:
        """Translates a single English sentence or a multi-sentence paragraph into Hindi."""
        try:
            clean_src = self._preprocess_en(text)
            if not clean_src:
                return ""

            # Split multi-sentence text on ., !, or ? followed by whitespace
            sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", clean_src) if s.strip()]
            translated_sentences = [
                self._translate_single_sentence(s, use_beam_search=use_beam_search)
                for s in sentences
            ]
            return " ".join(translated_sentences)

        except Exception as e:
            raise CustomException(e, sys)

    def translate_batch(self, sentences: list[str], use_beam_search: bool = True) -> list[str]:
        """Translates a list of English sentences/paragraphs into Hindi."""
        return [self.translate(s, use_beam_search=use_beam_search) for s in sentences]


if __name__ == "__main__":
    translator = PredictPipeline()
    samples = [
        "India is a diverse country with many languages.",
        "Can this model handle multiple lines? I am curious. Let's test my model for that.",
        "Could you please share the notes from today's meeting?",
    ]
    for en in samples:
        hi = translator.translate(en, use_beam_search=True)
        logger.info(f"EN: {en}  -->  HI: {hi}")
