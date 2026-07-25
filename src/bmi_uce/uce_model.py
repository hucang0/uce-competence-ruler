"""UCE model architecture used by the published 33-layer checkpoint.

Adapted from snap-stanford/UCE (MIT license), commit
9c416007be15ad6753dc84af4468c1dc10421ab9. The module names intentionally
match the released checkpoint state dictionary.
"""

from __future__ import annotations

import math

import torch
from torch import Tensor, nn
from torch.nn import TransformerEncoder, TransformerEncoderLayer


def full_block(in_features: int, out_features: int, p_drop: float = 0.1) -> nn.Sequential:
    return nn.Sequential(
        nn.Linear(in_features, out_features, bias=True),
        nn.LayerNorm(out_features),
        nn.GELU(),
        nn.Dropout(p=p_drop),
    )


class PositionalEncoding(nn.Module):
    def __init__(self, d_model: int, dropout: float = 0.1, max_len: int = 1536):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)
        position = torch.arange(max_len).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2) * (-math.log(10000.0) / d_model))
        pe = torch.zeros(max_len, 1, d_model)
        pe[:, 0, 0::2] = torch.sin(position * div_term)
        pe[:, 0, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe)

    def forward(self, x: Tensor) -> Tensor:
        return self.dropout(x + self.pe[: x.size(0)])


class TransformerModel(nn.Module):
    def __init__(
        self,
        token_dim: int = 5120,
        d_model: int = 1280,
        nhead: int = 20,
        d_hid: int = 5120,
        nlayers: int = 33,
        output_dim: int = 1280,
        dropout: float = 0.05,
        official_float_padding_mask: bool = True,
    ):
        super().__init__()
        self.model_type = "Transformer"
        self.pos_encoder = PositionalEncoding(d_model, dropout)
        self.d_model = d_model
        self.encoder = nn.Sequential(
            nn.Linear(token_dim, d_model),
            nn.GELU(),
            nn.LayerNorm(d_model),
        )
        encoder_layers = TransformerEncoderLayer(d_model, nhead, d_hid, dropout)
        self.transformer_encoder = TransformerEncoder(encoder_layers, nlayers)
        self.dropout = dropout
        self.decoder = nn.Sequential(
            full_block(d_model, 1024, dropout),
            full_block(1024, output_dim, dropout),
            full_block(output_dim, output_dim, dropout),
            nn.Linear(output_dim, output_dim),
        )
        self.binary_decoder = nn.Sequential(
            full_block(output_dim + 1280, 2048, dropout),
            full_block(2048, 512, dropout),
            full_block(512, 128, dropout),
            nn.Linear(128, 1),
        )
        self.gene_embedding_layer = nn.Sequential(
            nn.Linear(token_dim, d_model),
            nn.GELU(),
            nn.LayerNorm(d_model),
        )
        self.pe_embedding: nn.Embedding | None = None
        self.official_float_padding_mask = official_float_padding_mask

    def forward(self, src: Tensor, mask: Tensor) -> tuple[Tensor, Tensor]:
        src = self.encoder(src) * math.sqrt(self.d_model)
        src = self.pos_encoder(src)
        if self.official_float_padding_mask:
            padding_mask = 1.0 - mask
        else:
            padding_mask = mask == 0
        output = self.transformer_encoder(src, src_key_padding_mask=padding_mask)
        gene_output = self.decoder(output)
        embedding = nn.functional.normalize(gene_output[0, :, :], dim=1)
        return gene_output, embedding
