"""Unified Hybrid Retrieval Pipeline supporting all 8 ablation variants."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np

import config
from src.adaptive_gate import GateDecision, LogRegAdaptiveGate, MarginAdaptiveGate, fuse_scores
from src.minirag_baseline import MiniRAGRetriever
from src.vbert_baseline import ModernVBERTRetriever
from src.visual_graph import VisualAnchoredGraph


def reciprocal_rank_fusion(
    list_a: List[Tuple[str, float]],
    list_b: List[Tuple[str, float]],
    k: int = config.RRF_K,
    weight_a: float = 0.5,
    weight_b: float = 0.5,
) -> List[Tuple[str, float]]:
    """Standard static Reciprocal Rank Fusion."""
    scores: Dict[str, float] = {}
    for rank, (pid, _) in enumerate(list_a, start=1):
        scores[pid] = scores.get(pid, 0.0) + weight_a / (k + rank)
    for rank, (pid, _) in enumerate(list_b, start=1):
        scores[pid] = scores.get(pid, 0.0) + weight_b / (k + rank)
    return sorted(scores.items(), key=lambda x: x[1], reverse=True)


@dataclass
class RetrievalResult:
    variant: str
    results: List[Tuple[str, float]]
    text_score_ms: float
    visual_score_ms: float
    latency_ms: float
    visual_skipped: bool
    alpha: float
    num_visual_candidates: int


class HybridMultimodalPipeline:
    """Runs any of the ablation variants on the exact same query & indices."""

    SUPPORTED_VARIANTS = (
        "minirag_only",
        "modernvbert_only",
        "naive_rrf",
        "plus_visual_graph",
        "plus_adaptive_gate",
        "plus_logreg_gate",
        "full_system_2x",
        "full_system_4x",
    )

    def __init__(
        self,
        minirag: MiniRAGRetriever,
        vbert: ModernVBERTRetriever,
        visual_graph: VisualAnchoredGraph,
        gate: Optional[MarginAdaptiveGate] = None,
        logreg_gate: Optional[LogRegAdaptiveGate] = None,
        logreg_oof_probs: Optional[Dict[str, float]] = None,
    ) -> None:
        self.minirag = minirag
        self.vbert = vbert
        self.visual_graph = visual_graph
        self.gate = gate or MarginAdaptiveGate()
        self.logreg_gate = logreg_gate
        self.logreg_oof_probs = logreg_oof_probs or {}

    def retrieve(
        self,
        query: str,
        variant: str,
        top_k: int = config.FINAL_TOP_K,
        candidate_k: int = config.CANDIDATE_TOP_K,
        query_id: Optional[str] = None,
        query_embedding: Optional[np.ndarray] = None,
    ) -> RetrievalResult:
        if variant not in self.SUPPORTED_VARIANTS:
            raise ValueError(f"Unknown variant '{variant}'. Expected one of {self.SUPPORTED_VARIANTS}.")

        # 1) Paper Baseline 1: MiniRAG-inspired text+graph+chunk_dense only
        if variant == "minirag_only":
            res, t_ms = self.minirag.retrieve(query, top_k=top_k)
            return RetrievalResult(variant, res, t_ms, 0.0, t_ms, True, 1.0, 0)

        # 2) Paper Baseline 2: ModernVBERT only (full index scan at 1x)
        if variant == "modernvbert_only":
            res, v_ms = self.vbert.retrieve(query, top_k=top_k, pool_factor=1, candidate_page_ids=None)
            total_pages = len(self.vbert.load_index(1))
            return RetrievalResult(variant, res, 0.0, v_ms, v_ms, False, 0.0, total_pages)

        # 3) Engineering Baseline: Naive static 50/50 RRF over MiniRAG top-20 + full ModernVBERT (1x) top-20
        if variant == "naive_rrf":
            text_res, t_ms = self.minirag.retrieve(query, top_k=20)
            vis_res, v_ms = self.vbert.retrieve(query, top_k=20, pool_factor=1, candidate_page_ids=None)
            fused = reciprocal_rank_fusion(text_res, vis_res, k=config.RRF_K, weight_a=0.5, weight_b=0.5)
            total_pages = len(self.vbert.load_index(1))
            return RetrievalResult(variant, fused[:top_k], t_ms, v_ms, t_ms + v_ms, False, 0.5, total_pages)

        # 4) + Option 2: Decoupled coarse candidate expansion (top-15 raw + graph neighbors -> candidate_k)
        #    Raw MiniRAG text scores stay UNTOUCHED for ranking & fusion!
        if variant == "plus_visual_graph":
            t0 = time.perf_counter()
            text_seed, _ = self.minirag.retrieve(query, top_k=max(candidate_k, config.CORE_TEXT_TOP_K))
            cand_ids, raw_scores = self.visual_graph.get_candidate_pages_from_graph(
                query, self.minirag, top_k=candidate_k, core_k=config.CORE_TEXT_TOP_K, seed_results=text_seed
            )
            t_ms = (time.perf_counter() - t0) * 1000.0
            vis_res, v_ms = self.vbert.retrieve(query, top_k=len(cand_ids), pool_factor=1, candidate_page_ids=cand_ids)
            raw_list = [(pid, raw_scores.get(pid, 0.0)) for pid in cand_ids]
            raw_list.sort(key=lambda x: x[1], reverse=True)
            fused = reciprocal_rank_fusion(raw_list, vis_res, k=config.RRF_K, weight_a=0.5, weight_b=0.5)
            return RetrievalResult(variant, fused[:top_k], t_ms, v_ms, t_ms + v_ms, False, 0.5, len(cand_ids))

        # 5) + Option 2 + Option 1 (margin gate or balanced LogReg gate) and 6) + Option 3 (2x, 4x pooling)
        pool_factor = 1
        if variant == "full_system_2x":
            pool_factor = 2
        elif variant == "full_system_4x":
            pool_factor = 4

        t0 = time.perf_counter()
        text_seed, _ = self.minirag.retrieve(query, top_k=max(candidate_k, config.CORE_TEXT_TOP_K))
        cand_ids, raw_scores = self.visual_graph.get_candidate_pages_from_graph(
            query, self.minirag, top_k=candidate_k, core_k=config.CORE_TEXT_TOP_K, seed_results=text_seed
        )
        # Keep raw MiniRAG scores strictly untouched for candidate pool scoring & gating
        cand_text_scores = {pid: raw_scores.get(pid, 0.0) for pid in cand_ids}
        raw_ranked = sorted(cand_text_scores.items(), key=lambda x: x[1], reverse=True)

        if variant == "plus_logreg_gate":
            # Use out-of-fold probability when evaluating benchmark queries to guarantee ZERO leakage
            if query_id is not None and query_id in self.logreg_oof_probs:
                prob_vis = float(self.logreg_oof_probs[query_id])
            elif self.logreg_gate is not None:
                q_emb = query_embedding
                if q_emb is None:
                    q_emb = self.minirag._query_emb_cache.get(query)
                if q_emb is None and self.minirag.lm_client.embed_model:
                    q_emb = self.minirag.lm_client.embed([query])[0]
                prob_vis = self.logreg_gate.predict_visual_prob(q_emb) if q_emb is not None else 1.0
            else:
                prob_vis = 1.0
            ceiling = self.logreg_gate.skip_prob_visual_ceiling if self.logreg_gate is not None else 0.35
            skip_vis = prob_vis < ceiling
            alpha = 1.0 if skip_vis else float(
                np.clip(
                    config.GATE_ALPHA_MAX - (config.GATE_ALPHA_MAX - config.GATE_ALPHA_MIN) * prob_vis,
                    config.GATE_ALPHA_MIN,
                    config.GATE_ALPHA_MAX,
                )
            )
            decision = GateDecision(skip_vis, round(alpha, 4), 0.0, round(prob_vis, 4), "logreg_balanced_oof")
        else:
            decision = self.gate.decide(query, cand_text_scores)
        t_ms = (time.perf_counter() - t0) * 1000.0

        if decision.skip_visual:
            return RetrievalResult(
                variant=variant,
                results=raw_ranked[:top_k],
                text_score_ms=t_ms,
                visual_score_ms=0.0,
                latency_ms=t_ms,
                visual_skipped=True,
                alpha=decision.alpha,
                num_visual_candidates=0,
            )

        # Multimodal Stage-1 Union: combine text+graph candidates with ultra-fast
        # global 1-vector visual candidates (~50 KB index, <0.1 ms) so figure-heavy
        # pages with weak OCR (e.g., ArXivQA plots) are NOT dropped before MaxSim reranking.
        global_vis_ids, g_ms = self.vbert.retrieve_global_fast(query, top_k=20, pool_factor=4)
        union_ids: List[str] = list(dict.fromkeys(cand_ids + global_vis_ids))

        # Backfill raw text score map for any visual-only union candidates (0.0 if absent from seed)
        union_text_scores = {pid: raw_scores.get(pid, 0.0) for pid in union_ids}

        vis_res, v_ms = self.vbert.retrieve(query, top_k=len(union_ids), pool_factor=pool_factor, candidate_page_ids=union_ids)
        vis_scores = dict(vis_res)
        fused_map = fuse_scores(union_text_scores, vis_scores, alpha=decision.alpha)
        fused = sorted(fused_map.items(), key=lambda x: x[1], reverse=True)
        return RetrievalResult(
            variant=variant,
            results=fused[:top_k],
            text_score_ms=t_ms,
            visual_score_ms=g_ms + v_ms,
            latency_ms=t_ms + g_ms + v_ms,
            visual_skipped=False,
            alpha=decision.alpha,
            num_visual_candidates=len(union_ids),
        )
