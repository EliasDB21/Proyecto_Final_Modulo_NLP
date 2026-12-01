"""Arquitecturas desde cero: Modelo A (BiLSTM+Atención) y Modelos B/C (Transformer)."""

from __future__ import annotations

import math
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

from .data import PAD_IDX


def count_parameters(model: nn.Module) -> int:
    """Cuenta parámetros entrenables del modelo."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


# MODELO A: BiLSTM Encoder-Decoder con Atención Dinámica (Luong Dot-Product)

class BiLSTMEncoder(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        embed_dim: int = 256,
        hidden_dim: int = 256,
        num_layers: int = 2,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=PAD_IDX)
        self.dropout = nn.Dropout(dropout)
        self.lstm = nn.LSTM(
            embed_dim,
            hidden_dim,
            num_layers=num_layers,
            bidirectional=True,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.fc_h = nn.Linear(hidden_dim * 2, hidden_dim)
        self.fc_c = nn.Linear(hidden_dim * 2, hidden_dim)

    def forward(
        self, src: torch.Tensor, src_lens: torch.Tensor
    ) -> Tuple[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        embedded = self.dropout(self.embedding(src))
        packed = pack_padded_sequence(
            embedded, src_lens.cpu(), batch_first=True, enforce_sorted=False
        )
        packed_out, (h_n, c_n) = self.lstm(packed)
        enc_out, _ = pad_packed_sequence(
            packed_out, batch_first=True, total_length=src.size(1)
        )

        # Combinar direcciones forward/backward por capa
        num_layers = self.lstm.num_layers
        batch_size = src.size(0)
        h_n = h_n.view(num_layers, 2, batch_size, -1)
        c_n = c_n.view(num_layers, 2, batch_size, -1)
        h_cat = torch.cat([h_n[:, 0], h_n[:, 1]], dim=-1)
        c_cat = torch.cat([c_n[:, 0], c_n[:, 1]], dim=-1)

        dec_h = torch.tanh(self.fc_h(h_cat))
        dec_c = torch.tanh(self.fc_c(c_cat))
        return enc_out, (dec_h, dec_c)


class LuongAttention(nn.Module):
    """Atención dinámica de producto punto general (Luong)."""

    def __init__(self, enc_dim: int, dec_dim: int) -> None:
        super().__init__()
        self.proj = nn.Linear(enc_dim, dec_dim, bias=False)

    def forward(
        self,
        dec_hidden: torch.Tensor,
        enc_out: torch.Tensor,
        src_mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        # dec_hidden: (B, 1, dec_dim), enc_out: (B, S, enc_dim)
        keys = self.proj(enc_out)
        scores = torch.bmm(dec_hidden, keys.transpose(1, 2)).squeeze(1)  # (B, S)
        scores = scores.masked_fill(src_mask, float("-inf"))
        attn_weights = F.softmax(scores, dim=-1)  # (B, S)
        context = torch.bmm(attn_weights.unsqueeze(1), enc_out).squeeze(1)  # (B, enc_dim)
        return context, attn_weights


class BiLSTMAttnSeq2Seq(nn.Module):
    def __init__(
        self,
        src_vocab_size: int,
        tgt_vocab_size: int,
        embed_dim: int = 256,
        hidden_dim: int = 256,
        num_layers: int = 2,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        self.encoder = BiLSTMEncoder(
            src_vocab_size, embed_dim, hidden_dim, num_layers, dropout
        )
        self.tgt_embedding = nn.Embedding(
            tgt_vocab_size, embed_dim, padding_idx=PAD_IDX
        )
        self.dropout = nn.Dropout(dropout)
        self.attention = LuongAttention(hidden_dim * 2, hidden_dim)
        self.decoder_lstm = nn.LSTM(
            embed_dim + hidden_dim * 2,
            hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.fc_out = nn.Linear(hidden_dim + hidden_dim * 2, tgt_vocab_size)

    def forward(
        self,
        src: torch.Tensor,
        src_lens: torch.Tensor,
        tgt_input: torch.Tensor,
        teacher_forcing_ratio: float = 1.0,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        src_mask = src == PAD_IDX
        enc_out, (h, c) = self.encoder(src, src_lens)

        batch_size, tgt_len = tgt_input.shape
        outputs = []
        attentions = []

        dec_token = tgt_input[:, 0]
        context = torch.zeros(
            batch_size, enc_out.size(-1), device=src.device
        )

        for t in range(tgt_len):
            emb = self.dropout(self.tgt_embedding(dec_token))
            lstm_in = torch.cat([emb, context], dim=-1).unsqueeze(1)
            dec_out, (h, c) = self.decoder_lstm(lstm_in, (h, c))
            context, attn = self.attention(dec_out, enc_out, src_mask)
            logits = self.fc_out(torch.cat([dec_out.squeeze(1), context], dim=-1))

            outputs.append(logits.unsqueeze(1))
            attentions.append(attn.unsqueeze(1))

            if t + 1 < tgt_len:
                use_tf = torch.rand(1).item() < teacher_forcing_ratio
                dec_token = tgt_input[:, t + 1] if use_tf else logits.argmax(dim=-1)

        return torch.cat(outputs, dim=1), torch.cat(attentions, dim=1)


# MODELOS B y C: Transformer Encoder-Decoder

class PositionalEmbedding(nn.Module):
    """Positional Embedding con forma (1, max_seq_len, d_model) para batch_first=True."""

    def __init__(self, max_seq_len: int, d_model: int) -> None:
        super().__init__()
        pe = torch.zeros(max_seq_len, d_model)
        position = torch.arange(0, max_seq_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model)
        )
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        # Forma obligatoria: (1, max_seq_len, d_model)
        self.register_buffer("pe", pe.unsqueeze(0))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Suma a lo largo de la dimensión temporal x.size(1)
        return x + self.pe[:, : x.size(1), :]


class TransformerDecoderBlock(nn.Module):
    """Bloque Decoder que expone los pesos de Cross-Attention para visualización."""

    def __init__(
        self, d_model: int, num_heads: int, d_ff: int, dropout: float
    ) -> None:
        super().__init__()
        self.self_attn = nn.MultiheadAttention(
            d_model, num_heads, dropout=dropout, batch_first=True
        )
        self.cross_attn = nn.MultiheadAttention(
            d_model, num_heads, dropout=dropout, batch_first=True
        )
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),
        )
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.norm3 = nn.LayerNorm(d_model)
        self.drop = nn.Dropout(dropout)

    def forward(
        self,
        tgt: torch.Tensor,
        memory: torch.Tensor,
        tgt_mask: Optional[torch.Tensor] = None,
        tgt_key_padding_mask: Optional[torch.Tensor] = None,
        memory_key_padding_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        attn1, _ = self.self_attn(
            tgt,
            tgt,
            tgt,
            attn_mask=tgt_mask,
            key_padding_mask=tgt_key_padding_mask,
            need_weights=False,
        )
        x = self.norm1(tgt + self.drop(attn1))

        attn2, cross_weights = self.cross_attn(
            x,
            memory,
            memory,
            key_padding_mask=memory_key_padding_mask,
            need_weights=True,
            average_attn_weights=True,
        )
        x = self.norm2(x + self.drop(attn2))
        x = self.norm3(x + self.drop(self.ffn(x)))
        return x, cross_weights


class TransformerNMT(nn.Module):
    """Transformer Encoder-Decoder configurable (Modelo B compacto / Modelo C base)."""

    def __init__(
        self,
        src_vocab_size: int,
        tgt_vocab_size: int,
        d_model: int = 128,
        num_heads: int = 4,
        d_ff: int = 512,
        num_layers: int = 2,
        dropout: float = 0.1,
        max_seq_len: int = 256,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.src_emb = nn.Embedding(src_vocab_size, d_model, padding_idx=PAD_IDX)
        self.tgt_emb = nn.Embedding(tgt_vocab_size, d_model, padding_idx=PAD_IDX)
        self.pos_emb = PositionalEmbedding(max_seq_len, d_model)
        self.dropout = nn.Dropout(dropout)

        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=num_heads,
            dim_feedforward=d_ff,
            dropout=dropout,
            batch_first=True,
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=num_layers)
        self.decoder_layers = nn.ModuleList(
            [
                TransformerDecoderBlock(d_model, num_heads, d_ff, dropout)
                for _ in range(num_layers)
            ]
        )
        self.fc_out = nn.Linear(d_model, tgt_vocab_size)

    def forward(
        self, src: torch.Tensor, tgt_input: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        src_pad_mask = src == PAD_IDX
        tgt_pad_mask = tgt_input == PAD_IDX
        tgt_len = tgt_input.size(1)
        causal_mask = nn.Transformer.generate_square_subsequent_mask(
            tgt_len, device=tgt_input.device
        ).bool()

        src_x = self.dropout(self.pos_emb(self.src_emb(src) * math.sqrt(self.d_model)))
        memory = self.encoder(src_x, src_key_padding_mask=src_pad_mask)

        x = self.dropout(
            self.pos_emb(self.tgt_emb(tgt_input) * math.sqrt(self.d_model))
        )
        last_attn = None
        for layer in self.decoder_layers:
            x, last_attn = layer(
                x,
                memory,
                tgt_mask=causal_mask,
                tgt_key_padding_mask=tgt_pad_mask,
                memory_key_padding_mask=src_pad_mask,
            )

        logits = self.fc_out(x)
        return logits, last_attn
