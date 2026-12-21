import math
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.components.data_loader import BOS_IDX, EOS_IDX, PAD_IDX
from src.utils import load_config


@dataclass
class TransformerConfig:
    vocab_size: int = 16000
    d_model: int = 256  # Compact embedding size ideal for ~45k pairs
    nhead: int = 8  # 8 attention heads (32 dims per head)
    num_encoder_layers: int = 3
    num_decoder_layers: int = 3
    dim_feedforward: int = 1024
    dropout: float = 0.1
    max_seq_len: int = 128

    @classmethod
    def from_yaml(
        cls, config_path: str | Path = "config/config.yaml"
    ) -> "TransformerConfig":
        cfg = load_config(config_path)
        return cls(
            vocab_size=cfg["tokenizer"]["vocab_size"],
            d_model=cfg["model"]["d_model"],
            nhead=cfg["model"]["nhead"],
            num_encoder_layers=cfg["model"]["num_encoder_layers"],
            num_decoder_layers=cfg["model"]["num_decoder_layers"],
            dim_feedforward=cfg["model"]["dim_feedforward"],
            dropout=cfg["model"]["dropout"],
            max_seq_len=cfg["model"]["max_seq_len"],
        )


class PositionalEncoding(nn.Module):
    def __init__(self, d_model: int, dropout: float = 0.1, max_len: int = 512):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)

        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))

        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)  # Shape: (1, max_len, d_model)
        self.register_buffer("pe", pe)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x shape: (batch_size, seq_len, d_model)
        x = x + self.pe[:, : x.size(1), :]
        return self.dropout(x)


class HindSetuTransformer(nn.Module):
    def __init__(self, config: TransformerConfig | None = None):
        super().__init__()
        self.config = config or TransformerConfig.from_yaml()
        self.d_model = self.config.d_model

        # Shared token embedding for both English (src) and Hindi (tgt)
        self.embedding = nn.Embedding(self.config.vocab_size, self.config.d_model, padding_idx=PAD_IDX)
        self.pos_encoder = PositionalEncoding(self.config.d_model, self.config.dropout, self.config.max_seq_len)

        self.transformer = nn.Transformer(
            d_model=self.config.d_model,
            nhead=self.config.nhead,
            num_encoder_layers=self.config.num_encoder_layers,
            num_decoder_layers=self.config.num_decoder_layers,
            dim_feedforward=self.config.dim_feedforward,
            dropout=self.config.dropout,
            batch_first=True,
            norm_first=True,  # Pre-LN stabilizes training from scratch
        )

        self.fc_out = nn.Linear(self.config.d_model, self.config.vocab_size, bias=False)
        # Tie output projection weights with input embedding weights
        self.fc_out.weight = self.embedding.weight

        self._init_weights()

    def _init_weights(self) -> None:
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)

    def create_masks(
        self, src: torch.Tensor, tgt: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        # Key padding masks: True where token is <pad>
        src_pad_mask = src == PAD_IDX
        tgt_pad_mask = tgt == PAD_IDX

        # Causal mask for decoder self-attention
        tgt_seq_len = tgt.size(1)
        tgt_causal_mask = nn.Transformer.generate_square_subsequent_mask(
            tgt_seq_len, device=tgt.device, dtype=torch.bool
        )
        return src_pad_mask, tgt_pad_mask, tgt_causal_mask

    def forward(self, src: torch.Tensor, tgt: torch.Tensor) -> torch.Tensor:
        """
        src: (batch_size, src_len)
        tgt: (batch_size, tgt_len) -> shifted right (<bos> ... token_{T-1})
        Returns logits: (batch_size, tgt_len, vocab_size)
        """
        src_pad_mask, tgt_pad_mask, tgt_causal_mask = self.create_masks(src, tgt)

        # Reuse self.encode() instead of repeating src_emb + encoder logic
        memory = self.encode(src, src_pad_mask)
        tgt_emb = self.pos_encoder(self.embedding(tgt) * math.sqrt(self.d_model))

        out = self.transformer.decoder(
            tgt=tgt_emb,
            memory=memory,
            tgt_mask=tgt_causal_mask,
            tgt_key_padding_mask=tgt_pad_mask,
            memory_key_padding_mask=src_pad_mask,
        )
        return self.fc_out(out)

    def encode(self, src: torch.Tensor, src_pad_mask: torch.Tensor) -> torch.Tensor:
        src_emb = self.pos_encoder(self.embedding(src) * math.sqrt(self.d_model))
        return self.transformer.encoder(src_emb, src_key_padding_mask=src_pad_mask)

    def decode_step(
        self, tgt: torch.Tensor, memory: torch.Tensor, src_pad_mask: torch.Tensor
    ) -> torch.Tensor:
        tgt_pad_mask = tgt == PAD_IDX
        tgt_causal_mask = nn.Transformer.generate_square_subsequent_mask(
            tgt.size(1), device=tgt.device, dtype=torch.bool
        )
        tgt_emb = self.pos_encoder(self.embedding(tgt) * math.sqrt(self.d_model))
        out = self.transformer.decoder(
            tgt=tgt_emb,
            memory=memory,
            tgt_mask=tgt_causal_mask,
            tgt_key_padding_mask=tgt_pad_mask,
            memory_key_padding_mask=src_pad_mask,
        )
        return self.fc_out(out[:, -1, :])  # Logits for the next token only

    @torch.no_grad()
    def greedy_decode(self, src: torch.Tensor, max_len: int = 128) -> torch.Tensor:
        """Fast batched greedy decoding for validation BLEU."""
        self.eval()
        batch_size = src.size(0)
        device = src.device

        src_pad_mask = src == PAD_IDX
        memory = self.encode(src, src_pad_mask)

        ys = torch.full((batch_size, 1), BOS_IDX, dtype=torch.long, device=device)
        finished = torch.zeros(batch_size, dtype=torch.bool, device=device)

        for _ in range(max_len - 1):
            logits = self.decode_step(ys, memory, src_pad_mask)
            next_token = logits.argmax(dim=-1)
            ys = torch.cat([ys, next_token.unsqueeze(1)], dim=1)
            finished |= next_token == EOS_IDX
            if finished.all():
                break

        return ys

    @torch.no_grad()
    def beam_search_decode(
        self,
        src_single: torch.Tensor,
        beam_width: int = 4,
        length_penalty: float = 0.6,
        max_len: int = 128,
    ) -> list[int]:
        """Beam search with Wu et al. (2016) length normalization for a single sentence (1, src_len)."""
        self.eval()
        device = src_single.device
        src_pad_mask = src_single == PAD_IDX
        memory = self.encode(src_single, src_pad_mask)

        # Each beam item: (sequence_tensor, raw_log_prob_sum)
        beams: list[tuple[torch.Tensor, float]] = [
            (torch.tensor([[BOS_IDX]], dtype=torch.long, device=device), 0.0)
        ]
        completed: list[tuple[list[int], float]] = []

        def norm_score(log_prob: float, seq_len: int) -> float:
            # Google NMT length penalty: ((5 + len) / 6) ** alpha
            lp = ((5.0 + seq_len) / 6.0) ** length_penalty
            return log_prob / lp

        for _ in range(max_len - 1):
            candidates: list[tuple[torch.Tensor, float]] = []

            for seq, score in beams:
                if seq[0, -1].item() == EOS_IDX:
                    completed.append((seq[0].tolist(), norm_score(score, seq.size(1))))
                    continue

                logits = self.decode_step(seq, memory, src_pad_mask)
                log_probs = F.log_softmax(logits, dim=-1).squeeze(0)
                topk_log_probs, topk_ids = torch.topk(log_probs, beam_width)

                for k in range(beam_width):
                    next_id = topk_ids[k].view(1, 1)
                    next_seq = torch.cat([seq, next_id], dim=1)
                    next_score = score + topk_log_probs[k].item()
                    candidates.append((next_seq, next_score))

            if not candidates:
                break

            # Keep top beam_width candidates ranked by length-normalized score
            candidates.sort(key=lambda x: norm_score(x[1], x[0].size(1)), reverse=True)
            beams = candidates[:beam_width]

            # Early stopping once we have enough completed hypotheses
            if len(completed) >= beam_width:
                break

        if not completed:
            completed = [(seq[0].tolist(), norm_score(score, seq.size(1))) for seq, score in beams]

        completed.sort(key=lambda x: x[1], reverse=True)
        return completed[0][0]
