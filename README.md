# Multimodal MiniRAG + ModernVBERT

A lightweight, laptop-friendly **Multimodal Graph-RAG** system combining and enhancing two 2025 papers on Apple Silicon (M5 MacBook Air, 16 GB unified RAM):

1. **MiniRAG** (`arXiv:2501.06713`, `https://github.com/HKUDS/MiniRAG`) — lightweight graph-based RAG designed for small language models.
2. **ModernVBERT** (`arXiv:2510.01149`, `ModernVBERT/colmodernvbert-merged` via `colpali-engine@vbert`) — compact 250M-parameter visual document retriever with multi-vector patch embeddings and MaxSim late interaction.

## Three Novel Enhancements
- **Option 2 — Visual-Anchored Entity Graph (`src/visual_graph.py`):** Extends the chunk-entity NetworkX graph with `PageVisualNode` vertices linked to same-page text chunks and entities (`adjacent_edges=0` in `tatdqa_0.parquet` because sampled pages come from distinct PDFs). **Candidate pool expansion is decoupled from raw text scoring**: top-15 raw text pages + up to 10 graph-linked neighbors (`top_k=25`), keeping raw MiniRAG-inspired scores untouched for fusion.
- **Option 3 — Coarse-to-Fine Visual Reranking + Token Compression (`src/token_pooling.py`, `src/hybrid_pipeline.py`):** Reranks only the coarse top-25 candidate pages with `ColModernVBERT` MaxSim using `1x`, `2x`, and `4x` mean-pooled patch embeddings.
- **Option 1 — Adaptive Query-Aware Gating (`src/adaptive_gate.py`):** Zero-training score-margin (`s1 - s2`) + expanded visual/numerical/financial intent gate (`alpha ∈ [0.18, 0.80]`), plus a balanced `scikit-learn` Logistic Regression gate (`class_weight="balanced"`, evaluated with leakage-free 5-fold out-of-fold CV probabilities via `plus_logreg_gate`).

> **Important naming note:** The text+graph baseline (`minirag_only`) runs in `minirag_inspired_hybrid (bm25+graph+chunk_dense)` mode using regex entity extraction + BM25 + overlapping 1200-char chunk dense embeddings (`200` overlap, mean top-2 cosine sim via LM Studio `text-embedding-nomic-embed-text-v1.5`) — **NOT** official `HKUDS/MiniRAG` LLM entity extraction (`rag.insert()`).

## Hardware & Environment Notes
- Tested on **M5 MacBook Air (16 GB unified RAM, macOS, Python 3.12)**.
- PyTorch automatically uses **`mps`** when available with clean CPU fallback.
- Peak RAM during 80-page `ModernVBERT` encoding (`batch_size=2`, `float16`): **~2.29 GB** (well under 16 GB).
- **LM Studio:** OpenAI-compatible wrapper in `src/lmstudio_client.py` auto-detects loaded chat/embedding models from `http://localhost:1234/v1/models` and persists them to `.env`. If LM Studio is offline, retrieval ablations still run end-to-end using native OCR + BM25/entity graph, and generation metrics (`Token_F1`, `LLM_Judge_Acc`) are marked `N/A`.

## Dataset
- **Sources:** `vidore/tatdqa_test` shards 0+1 (`220` queries, official gold answers from `next-tat/TAT-DQA`) + `vidore/arxivqa_test_subsampled` (`80` scientific figure/paper queries).
- **Corpus:** **200 unique document pages**, **300 evaluation queries** (`table_chart`: 147, `multi_hop`: 113, `text_only`: 40; all 300 with gold answers).
- **Text Extraction:** Native macOS Apple Vision OCR (`scripts/mac_ocr.swift`, `195` OCR pages + `5` minimal-text figure-only metadata pages). Local PDFs placed in `data/raw_pdfs/` are also supported via `PyMuPDF` (`src/ingest.py`).

## Single-Command Run Instructions
```bash
cd multimodal-minirag-vbert
.venv/bin/python scripts/run_demo.py
```

Or run stages individually:
```bash
# 1. Prepare dataset & OCR text
.venv/bin/python -m scripts.setup_data

# 2. Run all 7 ablation variants
.venv/bin/python -m src.evaluate

# 3. Generate plots
.venv/bin/python -m scripts.plot_results

# (Optional) Train Logistic Regression gate when LM Studio embedding model is running
.venv/bin/python -m scripts.train_logreg_gate
```

## Issues Hit & Fixes Applied
1. **`hf_xet` stall on 292 MB `docvqa_test_subsampled`:** Switched to `vidore/tatdqa_test` shard 0 (68 MB) downloaded via `curl -L` (completed in 36s) and added local parquet loading in `scripts/setup_data.py`.
2. **Missing undeclared MiniRAG dependencies:** `vendor/MiniRAG/pyproject.toml` omits runtime imports (`json_repair`, `rouge`, `sentence-transformers<5`, `nano-vectordb`, `tiktoken`, etc.). Added explicit pins to `requirements.txt`.
3. **`datasets` vs `colpali-engine` `huggingface-hub` conflict:** `colpali-engine@vbert` requires `transformers==4.57.6` and `huggingface-hub==0.36.2`. Pinned `datasets==3.6.0` for compatibility.
4. **`colpali-engine@vbert` + `ModernVBERT/colmodernvbert-merged` loader incompatibilities (fixed in `src/vbert_baseline.py` without editing site-packages):**
   - `config.freeze_config` is `None` in the HF checkpoint → populated default dict before model init.
   - `init_language_model` reloaded base `vocab_size=50368` instead of merged `50408` → patched `init_language_model` to preserve `text_config.vocab_size`.
   - Checkpoint weight key prefixes differed (`model.vision_model.vision_model.*` → `model.vision_model.*`, `model.connector.modality_projection.weight` → `model.connector.modality_projection.proj.weight`) → remapped all **345 tensors** strictly (`missing=0, unexpected=0`).
   - `transformers 4.57` `additional_chat_templates` `TypeError` in `ColModernVBertProcessor.from_pretrained` → fell back cleanly to constructing the processor from `AutoImageProcessor` + `AutoTokenizer`.

## Measured Results Summary

### Visual Index Compression (Option 3, 200 pages)
| Pooling | Avg Vectors / Page | Disk Size (MB) | Reduction | Peak RSS (MB) |
| --- | --- | --- | --- | --- |
| `1x` | 1080.2 | 52.80 | 1.0x | 2633.8 |
| `2x` | 540.5 | 26.45 | 2.0x | 2633.8 |
| `4x` | 270.7 | 13.27 | 4.0x | 2633.8 |
| Global mean (Stage-1 union) | 1.0 | 0.05 | — | — |

### Ablation Table (200 pages, 300 queries; uniform `cpu` MaxSim, median-of-3-passes `mps` query-encode, 50 KB multimodal Stage-1 union; `GenEval` stratified `n=36`, `max_context_chars=6000` via `qwen/qwen3.5-9b`)
| variant | Recall@1 | R@1_95CI | Recall@5 | R@5_95CI | MRR@10 | NDCG@10 | Text_Score_ms | Visual_Encode_Score_ms | Total_Latency_ms | Skip_Rate_% | Visual_Index_MB | Token_F1 | LLM_Judge_Acc |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| minirag_only | 0.4667 | [0.410,0.527] | 0.7300 | [0.677,0.783] | 0.5766 | 0.6235 | 2.68 | 0.00 | 2.68 | 100.0 | 0.00 | 0.3132 | 0.2778 |
| modernvbert_only | 0.7233 | [0.670,0.773] | 0.8767 | [0.840,0.910] | 0.7902 | 0.8215 | 0.00 | 21.96 | 21.96 | 0.0 | 52.80 | 0.3032 | 0.2500 |
| naive_rrf | 0.5900 | [0.533,0.643] | 0.8667 | [0.830,0.903] | 0.7088 | 0.7598 | 2.99 | 21.84 | 24.84 | 0.0 | 52.80 | 0.3197 | 0.2500 |
| plus_visual_graph | 0.5667 | [0.513,0.623] | 0.7700 | [0.720,0.817] | 0.6514 | 0.6850 | 3.00 | 12.84 | 15.83 | 0.0 | 52.80 | 0.2976 | 0.2500 |
| plus_adaptive_gate | 0.6400 | [0.587,0.697] | 0.8600 | [0.820,0.897] | 0.7337 | 0.7715 | 3.13 | 13.24 | 16.37 | 3.7 | 52.85 | 0.2952 | 0.2500 |
| plus_logreg_gate | 0.6100 | [0.553,0.667] | 0.8167 | [0.773,0.857] | 0.6983 | 0.7356 | 3.31 | 12.73 | 16.03 | 7.0 | 52.85 | 0.2989 | 0.2778 |
| full_system_2x | 0.6500 | [0.593,0.703] | 0.8500 | [0.810,0.890] | 0.7344 | 0.7710 | 3.18 | 13.02 | 16.20 | 3.7 | 26.50 | 0.2966 | 0.2500 |
| full_system_4x | 0.6333 | [0.577,0.687] | 0.8533 | [0.817,0.890] | 0.7302 | 0.7681 | 3.88 | 13.06 | 16.94 | 3.7 | 13.32 | 0.3084 | 0.2500 |

Full category breakdown and plots are saved in:
- `results/ablation_table.csv`
- `results/ablation_table.md`
- `results/category_breakdown.csv`
- `results/plots/recall_vs_latency.png`
- `results/plots/storage_vs_recall.png`
- `results/plots/category_breakdown.png`
