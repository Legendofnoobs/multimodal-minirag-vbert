"""Baseline 2: ModernVBERT (ColModernVBERT) visual document indexing & MaxSim retrieval."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import torch
from PIL import Image
from tqdm import tqdm

import config
from src.ingest import PageRecord
from src.token_pooling import load_visual_index, save_pooled_indices


def _safe_to_device(tensor_or_batch, device: str):
    """Move tensor or BatchFeature dict to device with clean CPU fallback."""
    if hasattr(tensor_or_batch, "to"):
        try:
            return tensor_or_batch.to(device)
        except Exception:
            return tensor_or_batch.to("cpu")
    return tensor_or_batch


def maxsim_score(query_emb: torch.Tensor, doc_emb: torch.Tensor, device: str = "cpu") -> float:
    """Compute ColBERT/ColModernVBERT MaxSim late-interaction score.

    Args:
        query_emb: [Q, D]
        doc_emb: [P, D]
    Returns:
        Sum over query tokens of the max cosine/dot similarity across document patch tokens.
    """
    try:
        q = query_emb.to(device=device, dtype=torch.float32)
        d = doc_emb.to(device=device, dtype=torch.float32)
        sim = torch.matmul(q, d.transpose(0, 1))  # [Q, P]
        return float(sim.max(dim=1).values.sum().item())
    except Exception:
        q = query_emb.to(device="cpu", dtype=torch.float32)
        d = doc_emb.to(device="cpu", dtype=torch.float32)
        sim = torch.matmul(q, d.transpose(0, 1))
        return float(sim.max(dim=1).values.sum().item())


class ModernVBERTRetriever:
    """Wrapper around ModernVBERT/colmodernvbert-merged using colpali-engine."""

    def __init__(
        self,
        model_name: str = config.VBERT_MODEL_NAME,
        device: Optional[str] = None,
        batch_size: int = config.VBERT_BATCH_SIZE,
    ) -> None:
        self.model_name = model_name
        self.device = device or config.get_device()
        self.batch_size = batch_size
        self.model = None
        self.processor = None
        self.indices: Dict[int, Dict[str, torch.Tensor]] = {}
        self._query_cache: Dict[str, torch.Tensor] = {}
        self._global_matrix: Optional[torch.Tensor] = None
        self._global_ids: List[str] = []

    def load_model(self) -> None:
        """Lazily load ColModernVBert and processor onto MPS (or CPU fallback)."""
        if self.model is not None and self.processor is not None:
            return

        # Support both class names across colpali-engine vbert branch revisions
        import colpali_engine.models as cm

        model_cls = getattr(cm, "ColModernVBert", None) or getattr(cm, "ColModernVBERT", None)
        proc_cls = getattr(cm, "ColModernVBertProcessor", None) or getattr(cm, "ColModernVBERTProcessor", None)
        if model_cls is None or proc_cls is None:
            available = [n for n in dir(cm) if "modern" in n.lower() or "vbert" in n.lower()]
            raise ImportError(
                f"ColModernVBert model/processor not found in colpali_engine.models. "
                f"Available matching symbols: {available}"
            )

        dtype = torch.float16 if self.device == "mps" else torch.float32
        print(f"[ModernVBERT] Loading {self.model_name} on device={self.device} dtype={dtype} ...")

        # Workaround for colpali-engine@vbert bugs with ModernVBERT/colmodernvbert-merged:
        # (1) config.freeze_config is None in the HF checkpoint config.json
        # (2) init_language_model reloads base text_model_config (50368) instead of merged vocab_size (50408)
        cfg_cls = getattr(model_cls, "config_class", None)
        model_cfg = cfg_cls.from_pretrained(self.model_name) if cfg_cls is not None else None
        if model_cfg is not None:
            if getattr(model_cfg, "freeze_config", None) is None:
                model_cfg.freeze_config = {"freeze_text_layers": False, "freeze_vision_layers": False}
            merged_vocab = getattr(getattr(model_cfg, "text_config", None), "vocab_size", None)
            if merged_vocab is not None:
                from colpali_engine.models.modernvbert import modeling_modernvbert as mv
                if not getattr(mv.ModernVBertModel, "_vocab_patched", False):
                    @staticmethod
                    def _patched_init_lm(cfg):
                        from transformers import AutoConfig, AutoModel
                        tm_cfg = AutoConfig.from_pretrained(
                            cfg.text_config.text_model_name,
                            _attn_implementation=cfg._attn_implementation,
                            trust_remote_code=True,
                        )
                        tm_cfg.vocab_size = cfg.text_config.vocab_size
                        tm = AutoModel.from_config(tm_cfg, trust_remote_code=True)
                        embed_layer = mv.DecoupledEmbedding(
                            num_embeddings=tm_cfg.vocab_size,
                            num_additional_embeddings=cfg.additional_vocab_size,
                            embedding_dim=cfg.hidden_size,
                            partially_freeze=cfg.freeze_config["freeze_text_layers"],
                            padding_idx=cfg.pad_token_id,
                        )
                        tm.set_input_embeddings(embed_layer)
                        return tm

                    mv.ModernVBertModel.init_language_model = _patched_init_lm
                    mv.ModernVBertModel._vocab_patched = True

        # Build model and load checkpoint strictly with exact key remapping
        # for ModernVBERT/colmodernvbert-merged vs colpali-engine@vbert:
        #   model.vision_model.vision_model.* -> model.vision_model.*
        #   model.connector.modality_projection.weight -> model.connector.modality_projection.proj.weight
        from huggingface_hub import hf_hub_download
        from safetensors.torch import load_file
        from transformers import AutoImageProcessor, AutoTokenizer

        model = model_cls(model_cfg) if model_cfg is not None else model_cls.from_pretrained(self.model_name)
        weights_path = hf_hub_download(repo_id=self.model_name, filename="model.safetensors")
        raw_sd = load_file(weights_path, device="cpu")
        remapped_sd = {}
        for k, v in raw_sd.items():
            nk = k
            if nk.startswith("model.vision_model.vision_model."):
                nk = nk.replace("model.vision_model.vision_model.", "model.vision_model.", 1)
            elif nk == "model.connector.modality_projection.weight":
                nk = "model.connector.modality_projection.proj.weight"
            remapped_sd[nk] = v
        incompatible = model.load_state_dict(remapped_sd, strict=False)
        print(
            f"[ModernVBERT] Loaded {len(remapped_sd)} tensors "
            f"(missing={len(incompatible.missing_keys)}, unexpected={len(incompatible.unexpected_keys)})"
        )
        if incompatible.missing_keys:
            print(f"[ModernVBERT] Missing keys sample: {incompatible.missing_keys[:5]}")

        try:
            self.model = model.to(device=self.device, dtype=dtype).eval()
        except Exception as exc:
            print(f"[ModernVBERT] Warning: MPS move failed ({exc}); falling back to CPU float32.")
            self.device = "cpu"
            self.model = model.to(device="cpu", dtype=torch.float32).eval()

        try:
            self.processor = proc_cls.from_pretrained(self.model_name)
        except TypeError:
            img_proc = AutoImageProcessor.from_pretrained(self.model_name)
            tok = AutoTokenizer.from_pretrained(self.model_name)
            self.processor = proc_cls(image_processor=img_proc, tokenizer=tok, image_seq_len=64)

    @torch.inference_mode()
    def encode_images(self, image_paths: List[str]) -> List[torch.Tensor]:
        """Encode page images into multi-vector patch embeddings (returned on CPU float16)."""
        self.load_model()
        outputs: List[torch.Tensor] = []
        for i in tqdm(range(0, len(image_paths), self.batch_size), desc="Encoding page images"):
            batch_paths = image_paths[i : i + self.batch_size]
            images = [Image.open(p).convert("RGB") for p in batch_paths]
            batch = self.processor.process_images(images)
            batch = _safe_to_device(batch, self.device)
            try:
                emb = self.model(**batch)
            except Exception as exc:
                print(f"[ModernVBERT] MPS forward failed ({exc}); retrying batch on CPU.")
                self.model = self.model.to("cpu").float()
                self.device = "cpu"
                batch = _safe_to_device(batch, "cpu")
                emb = self.model(**batch)
            for j in range(emb.shape[0]):
                outputs.append(emb[j].detach().cpu().to(torch.float16))
            config.clear_device_cache()
        return outputs

    @torch.inference_mode()
    def encode_query(self, query: str) -> torch.Tensor:
        """Encode a single text query into multi-vector token embeddings (cached in RAM)."""
        if query in self._query_cache:
            return self._query_cache[query]
        self.load_model()
        batch = self.processor.process_queries([query])
        batch = _safe_to_device(batch, self.device)
        try:
            emb = self.model(**batch)[0].detach().cpu().to(torch.float32)
        except Exception as exc:
            print(f"[ModernVBERT] MPS query encode failed ({exc}); retrying on CPU.")
            self.model = self.model.to("cpu").float()
            self.device = "cpu"
            batch = _safe_to_device(batch, "cpu")
            emb = self.model(**batch)[0].detach().cpu().to(torch.float32)
        self._query_cache[query] = emb
        return emb

    def build_and_save_indices(
        self,
        pages: List[PageRecord],
        out_dir: Path = config.VISUAL_INDEX_DIR,
    ) -> Dict[str, dict]:
        """Precompute 1x embeddings and save 1x, 2x, and 4x pooled indices to disk."""
        paths = [p.image_path for p in pages]
        embs = self.encode_images(paths)
        full_map = {p.page_id: e for p, e in zip(pages, embs)}
        stats = save_pooled_indices(full_map, out_dir=out_dir, factors=(1, 2, 4))
        self.indices[1] = load_visual_index(1, out_dir)
        self.indices[2] = load_visual_index(2, out_dir)
        self.indices[4] = load_visual_index(4, out_dir)
        config.clear_device_cache()
        return stats

    def load_index(self, factor: int = 1, index_dir: Path = config.VISUAL_INDEX_DIR) -> Dict[str, torch.Tensor]:
        if factor not in self.indices:
            self.indices[factor] = load_visual_index(factor=factor, index_dir=index_dir)
        return self.indices[factor]

    def ensure_global_index(self, pool_factor: int = 4) -> None:
        """Build a tiny 1-vector-per-page (128-dim) global mean index (~50 KB for 200 pages)
        from the compressed pool_4x embeddings for sub-millisecond Stage-1 visual recall."""
        if self._global_matrix is not None and self._global_ids:
            return
        idx = self.load_index(factor=pool_factor)
        ids: List[str] = []
        vecs: List[torch.Tensor] = []
        for pid, emb in idx.items():
            g = emb.float().mean(dim=0)
            g = g / (g.norm(p=2) + 1e-8)
            ids.append(pid)
            vecs.append(g)
        self._global_ids = ids
        self._global_matrix = torch.stack(vecs, dim=0)  # [N, 128]

    def retrieve_global_fast(self, query: str, top_k: int = 20, pool_factor: int = 4) -> Tuple[List[str], float]:
        """Ultra-fast single-vector cosine scan across all pages (<0.1 ms)."""
        self.ensure_global_index(pool_factor=pool_factor)
        q_emb = self.encode_query(query)
        t0 = time.perf_counter()
        qg = q_emb.float().mean(dim=0)
        qg = qg / (qg.norm(p=2) + 1e-8)
        sims = torch.matmul(self._global_matrix, qg)  # [N]
        k = min(top_k, sims.shape[0])
        top_idx = torch.topk(sims, k=k).indices.tolist()
        ids = [self._global_ids[i] for i in top_idx]
        return ids, (time.perf_counter() - t0) * 1000.0

    def retrieve(
        self,
        query: str,
        top_k: int = config.CANDIDATE_TOP_K,
        pool_factor: int = 1,
        candidate_page_ids: Optional[Iterable[str]] = None,
    ) -> Tuple[List[Tuple[str, float]], float]:
        """Score pages using MaxSim. Returns ([(page_id, score), ...], latency_ms)."""
        index = self.load_index(factor=pool_factor)
        q_emb = self.encode_query(query)

        t0 = time.perf_counter()
        if candidate_page_ids is not None:
            target_ids = [pid for pid in candidate_page_ids if pid in index]
        else:
            target_ids = list(index.keys())

        scores: List[Tuple[str, float]] = []
        # Strictly uniform MaxSim scoring device across ALL variants for fair latency comparison
        score_device = config.MAXSIM_DEVICE
        for pid in target_ids:
            s = maxsim_score(q_emb, index[pid], device=score_device)
            scores.append((pid, s))
        scores.sort(key=lambda x: x[1], reverse=True)
        latency_ms = (time.perf_counter() - t0) * 1000.0
        return scores[:top_k], latency_ms
