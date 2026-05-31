"""Save/load learned <S*> token embeddings.

Format: a dict {"token": str, "embed_te1": Tensor, "embed_te2": Tensor}
SDXL has two text encoders; each contributes its own embedding row.
"""
from __future__ import annotations

from pathlib import Path

import torch


def save_token(
    path: str | Path,
    token: str,
    embed_te1: torch.Tensor,
    embed_te2: torch.Tensor,
) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {"token": token, "embed_te1": embed_te1.detach().cpu(), "embed_te2": embed_te2.detach().cpu()},
        path,
    )
    return path


def load_token(path: str | Path) -> dict:
    state = torch.load(Path(path), map_location="cpu")
    required = {"token", "embed_te1", "embed_te2"}
    missing = required - set(state.keys())
    if missing:
        raise ValueError(f"Token checkpoint missing keys: {missing}")
    return state


if __name__ == "__main__":
    import tempfile

    with tempfile.TemporaryDirectory() as tmp:
        p = Path(tmp) / "tok.pt"
        save_token(p, "<S*>", torch.randn(768), torch.randn(1280))
        loaded = load_token(p)
        assert loaded["token"] == "<S*>"
        assert loaded["embed_te1"].shape == (768,)
        assert loaded["embed_te2"].shape == (1280,)
        print("checkpoint smoke OK")
