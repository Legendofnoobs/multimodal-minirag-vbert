"""Option 3: Patch embedding mean token pooling (1x, 2x, 4x) and storage benchmarking."""

from __future__ import annotations

import json
import resource
from pathlib import Path
from typing import Dict

import torch
import torch.nn.functional as F

import config


def pool_patch_embeddings(emb_tensor: torch.Tensor, factor: int) -> torch.Tensor:
    """Mean-pool patch embeddings along the sequence dimension.

    Args:
        emb_tensor: Shape [num_patches, dim] (or [batch, num_patches, dim]).
        factor: Pooling factor in {1, 2, 4}. factor=1 returns the tensor unchanged.

    Returns:
        L2-normalized pooled tensor with the same rank and feature dim.
    """
    if factor not in (1, 2, 4):
        raise ValueError(f"Unsupported pooling factor: {factor}. Use 1, 2, or 4.")
    if factor == 1:
        return F.normalize(emb_tensor.float(), p=2, dim=-1).to(emb_tensor.dtype)

    squeeze = False
    x = emb_tensor.float()
    if x.ndim == 2:
        x = x.unsqueeze(0)
        squeeze = True

    b, seq_len, dim = x.shape
    pad = (factor - (seq_len % factor)) % factor
    if pad > 0:
        x = F.pad(x, (0, 0, 0, pad), mode="constant", value=0.0)
        seq_len += pad

    # Reshape into [B, seq_len // factor, factor, dim] and mean-pool over factor
    pooled = x.view(b, seq_len // factor, factor, dim).mean(dim=2)
    pooled = F.normalize(pooled, p=2, dim=-1)

    if squeeze:
        pooled = pooled.squeeze(0)
    return pooled.to(emb_tensor.dtype)


def save_pooled_indices(
    full_embeddings: Dict[str, torch.Tensor],
    out_dir: Path = config.VISUAL_INDEX_DIR,
    factors: tuple[int, ...] = (1, 2, 4),
) -> Dict[str, dict]:
    """Save 1x, 2x, and 4x pooled visual indices and record disk size & peak RSS."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stats: Dict[str, dict] = {}

    for factor in factors:
        subdir = out_dir / f"pool_{factor}x"
        subdir.mkdir(parents=True, exist_ok=True)
        payload: Dict[str, torch.Tensor] = {}
        total_vectors = 0

        for page_id, tensor in full_embeddings.items():
            pooled = pool_patch_embeddings(tensor.detach().cpu(), factor=factor).to(torch.float16)
            payload[page_id] = pooled
            total_vectors += int(pooled.shape[0])

        index_file = subdir / "embeddings.pt"
        torch.save(payload, index_file)
        size_mb = index_file.stat().st_size / (1024 * 1024)
        peak_rss_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024 * 1024)  # bytes on macOS

        stats[f"{factor}x"] = {
            "factor": factor,
            "path": str(index_file),
            "num_pages": len(payload),
            "avg_vectors_per_page": round(total_vectors / max(len(payload), 1), 1),
            "size_mb": round(size_mb, 3),
            "peak_rss_mb": round(peak_rss_mb, 1),
        }

    stats_path = out_dir / "pooling_stats.json"
    stats_path.write_text(json.dumps(stats, indent=2), encoding="utf-8")
    return stats


def load_visual_index(factor: int = 1, index_dir: Path = config.VISUAL_INDEX_DIR) -> Dict[str, torch.Tensor]:
    index_file = Path(index_dir) / f"pool_{factor}x" / "embeddings.pt"
    if not index_file.exists():
        raise FileNotFoundError(f"Visual index not found: {index_file}")
    return torch.load(index_file, map_location="cpu", weights_only=True)


def get_index_size_mb(factor: int = 1, index_dir: Path = config.VISUAL_INDEX_DIR) -> float:
    index_file = Path(index_dir) / f"pool_{factor}x" / "embeddings.pt"
    if not index_file.exists():
        return 0.0
    return round(index_file.stat().st_size / (1024 * 1024), 3)
