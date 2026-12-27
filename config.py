"""Central configuration for the Multimodal MiniRAG + ModernVBERT system."""

from __future__ import annotations

import os
from pathlib import Path
from dotenv import load_dotenv

# Project root is the directory containing this file.
ROOT_DIR = Path(__file__).resolve().parent
load_dotenv(ROOT_DIR / ".env", override=False)

# Directories
DATA_DIR = ROOT_DIR / "data"
RAW_PDFS_DIR = DATA_DIR / "raw_pdfs"
PAGE_IMAGES_DIR = DATA_DIR / "page_images"
PAGES_META_PATH = DATA_DIR / "pages_metadata.json"
EVAL_QUERIES_PATH = DATA_DIR / "eval_queries.json"

ARTIFACTS_DIR = ROOT_DIR / "artifacts"
MINIRAG_INDEX_DIR = ARTIFACTS_DIR / "minirag_index"
VISUAL_INDEX_DIR = ARTIFACTS_DIR / "visual_index"
VISUAL_GRAPH_PATH = MINIRAG_INDEX_DIR / "visual_anchored_graph.pkl"
VISUAL_GRAPH_JSON_PATH = MINIRAG_INDEX_DIR / "visual_anchored_graph_stats.json"

RESULTS_DIR = ROOT_DIR / "results"
PLOTS_DIR = RESULTS_DIR / "plots"

# LM Studio OpenAI-compatible endpoint
LMSTUDIO_BASE_URL = os.getenv("LMSTUDIO_BASE_URL", "http://localhost:1234/v1")
LMSTUDIO_API_KEY = os.getenv("LMSTUDIO_API_KEY", "lm-studio")
LMSTUDIO_CHAT_MODEL = os.getenv("LMSTUDIO_CHAT_MODEL", "")
LMSTUDIO_EMBED_MODEL = os.getenv("LMSTUDIO_EMBED_MODEL", "")
LMSTUDIO_EMBED_DIM = int(os.getenv("LMSTUDIO_EMBED_DIM", "768"))

# Visual retriever model (ModernVBERT)
VBERT_MODEL_NAME = os.getenv("VBERT_MODEL_NAME", "ModernVBERT/colmodernvbert-merged")
VBERT_BATCH_SIZE = int(os.getenv("VBERT_BATCH_SIZE", "2"))
PDF_DPI = int(os.getenv("PDF_DPI", "150"))

# Retrieval & Enhancement Hyperparameters
CANDIDATE_TOP_K = 25          # Coarse-to-fine candidate pool (Option 2/3): 15 raw + up to 10 graph neighbors
CORE_TEXT_TOP_K = 15          # Unmodified raw MiniRAG seed pages before graph expansion
FINAL_TOP_K = 10              # Retrieved pages evaluated for MRR@10 / NDCG@10
RRF_K = 60                    # Standard RRF smoothing constant
ADJACENT_PAGE_EDGES = True    # Option 2: connect adjacent ±1 pages when multi-page docs exist

# Option 1: Adaptive Query-Aware Gate hyperparameters
GATE_MARGIN_THRESHOLD = float(os.getenv("GATE_MARGIN_THRESHOLD", "0.35"))
GATE_ALPHA_MIN = float(os.getenv("GATE_ALPHA_MIN", "0.18"))   # Low -> trust ModernVBERT more (visual/numeric)
GATE_ALPHA_MAX = float(os.getenv("GATE_ALPHA_MAX", "0.80"))   # High -> trust text more (pure text)

# MaxSim scoring device for strictly apples-to-apples latency benchmarking ("cpu" or "mps")
MAXSIM_DEVICE = os.getenv("MAXSIM_DEVICE", "cpu")

# Dataset defaults
VIDORE_DATASET_NAME = os.getenv("VIDORE_DATASET_NAME", "vidore/docvqa_test_subsampled")
MAX_EVAL_PAGES = int(os.getenv("MAX_EVAL_PAGES", "80"))
MAX_GEN_EVAL_QUERIES = int(os.getenv("MAX_GEN_EVAL_QUERIES", "36"))  # Stratified: 12 per category when available

# Ensure directories exist at import time
for _d in (RAW_PDFS_DIR, PAGE_IMAGES_DIR, MINIRAG_INDEX_DIR, VISUAL_INDEX_DIR, RESULTS_DIR, PLOTS_DIR):
    _d.mkdir(parents=True, exist_ok=True)


def get_device() -> str:
    """Return 'mps' on Apple Silicon when available, else 'cpu'."""
    try:
        import torch
        if torch.backends.mps.is_available():
            return "mps"
    except Exception:
        pass
    return "cpu"


def clear_device_cache() -> None:
    """Release cached accelerator memory between pipeline stages."""
    try:
        import torch
        if torch.backends.mps.is_available():
            torch.mps.empty_cache()
        elif torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass
