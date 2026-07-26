"""Load the released UCE checkpoint without modifying its parameters."""
from __future__ import annotations

from pathlib import Path

import torch
from torch import nn

from .uce_model import TransformerModel


def load_published_uce_model(
    checkpoint: Path,
    device: torch.device,
    official_float_padding_mask: bool,
) -> TransformerModel:
    print(f"Loading UCE checkpoint: {checkpoint.name}", flush=True)
    state = torch.load(
        checkpoint,
        map_location="cpu",
        weights_only=True,
        mmap=True,
    )
    if "pe_embedding.weight" not in state:
        raise KeyError("Published checkpoint lacks pe_embedding.weight")
    model = TransformerModel(
        token_dim=5120,
        d_model=1280,
        nhead=20,
        d_hid=5120,
        nlayers=33,
        output_dim=1280,
        dropout=0.05,
        official_float_padding_mask=official_float_padding_mask,
    )
    model.pe_embedding = nn.Embedding.from_pretrained(
        state["pe_embedding.weight"],
        freeze=True,
    )
    incompatible = model.load_state_dict(state, strict=True, assign=True)
    if incompatible.missing_keys or incompatible.unexpected_keys:
        raise RuntimeError(f"Checkpoint incompatibility: {incompatible}")
    del state
    return model.eval().to(device)
