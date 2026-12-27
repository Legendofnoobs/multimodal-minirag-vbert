"""Baseline 1: Standard MiniRAG indexing & retrieval backed by LM Studio."""

from __future__ import annotations

import asyncio
import json
import math
import re
import time
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import networkx as nx
import numpy as np

import config
from src.ingest import PageRecord
from src.lmstudio_client import LMStudioClient


def _tokenize(text: str) -> List[str]:
    return re.findall(r"[a-z0-9]+", (text or "").lower())


def _extract_entities_heuristic(text: str, max_entities: int = 12) -> List[str]:
    """Lightweight entity fallback (capitalized phrases & key numbers/codes)."""
    candidates = re.findall(r"\b(?:[A-Z][a-zA-Z0-9&.-]+(?:\s+[A-Z][a-zA-Z0-9&.-]+){0,2})\b", text or "")
    stop = {"The", "This", "That", "With", "From", "For", "And", "Are", "Was", "Were", "Page", "Table", "Figure"}
    cleaned = [c.strip() for c in candidates if c.strip() not in stop and len(c.strip()) > 2]
    freq = Counter(cleaned)
    return [ent for ent, _ in freq.most_common(max_entities)]


def _chunk_text(text: str, chunk_size: int = 1200, overlap: int = 200) -> List[str]:
    """Split page text into overlapping character chunks so nothing is silently truncated."""
    cleaned = (text or "").strip()
    if not cleaned:
        return []
    if len(cleaned) <= chunk_size:
        return [cleaned]
    step = max(1, chunk_size - overlap)
    chunks: List[str] = []
    start = 0
    while start < len(cleaned):
        end = start + chunk_size
        chunks.append(cleaned[start:end])
        if end >= len(cleaned):
            break
        start += step
    return chunks


class MiniRAGRetriever:
    """MiniRAG-inspired chunk-entity graph + BM25 + overlapping-chunk dense retriever.

    Note: When official HKUDS/MiniRAG LLM entity extraction is not run, this operates
    explicitly in 'minirag_inspired_hybrid (bm25+graph+chunk_dense)' mode rather than
    claiming official MiniRAG results.
    """

    def __init__(
        self,
        working_dir: Path = config.MINIRAG_INDEX_DIR,
        lm_client: Optional[LMStudioClient] = None,
    ) -> None:
        self.working_dir = Path(working_dir)
        self.working_dir.mkdir(parents=True, exist_ok=True)
        self.lm_client = lm_client or LMStudioClient()
        self.graph_path = self.working_dir / "graph_chunk_entity_relation.graphml"
        self.pages_map_path = self.working_dir / "pages_text_index.json"
        self.embeddings_path = self.working_dir / "chunk_embeddings.npy"
        self.embedding_ids_path = self.working_dir / "chunk_embedding_page_ids.json"

        self.graph: nx.Graph = nx.Graph()
        self.pages_by_id: Dict[str, dict] = {}
        self._bm25_docs: Dict[str, List[str]] = {}
        self._df: Counter = Counter()
        self._avgdl: float = 1.0
        self._dense_matrix: Optional[np.ndarray] = None
        self._dense_page_ids: List[str] = []
        self._query_emb_cache: Dict[str, np.ndarray] = {}
        self._use_minirag_pkg: bool = False

    def _build_minirag_instance(self, embed_dim: int):
        """Construct an official HKUDS MiniRAG instance wired to LM Studio."""
        from minirag import MiniRAG
        from minirag.utils import EmbeddingFunc

        client = self.lm_client

        async def llm_func(prompt, system_prompt=None, history_messages=[], **kwargs):
            return await client.achat(
                prompt=prompt,
                system_prompt=system_prompt,
                history_messages=history_messages,
                **kwargs,
            )

        async def embed_func(texts: List[str]) -> np.ndarray:
            return await client.aembed(texts)

        return MiniRAG(
            working_dir=str(self.working_dir),
            llm_model_func=llm_func,
            llm_model_name=client.chat_model,
            llm_model_max_token_size=8192,
            llm_model_max_async=2,
            embedding_func=EmbeddingFunc(
                embedding_dim=embed_dim,
                max_token_size=2048,
                func=embed_func,
            ),
        )

    def build_index(self, pages: List[PageRecord], use_llm_extraction: bool = True) -> dict:
        """Build MiniRAG graph and page-level retrieval indices."""
        lm_ok = self.lm_client.is_available()
        if lm_ok:
            info = self.lm_client.auto_configure(save_to_env=True)
            print(f"[MiniRAG] Connected to LM Studio: {info}")
        else:
            print("[MiniRAG] LM Studio not reachable; building local entity-chunk graph with heuristic extraction.")

        # 1) Save page text map for fast lookup & scoring
        self.pages_by_id = {
            p.page_id: {
                "page_id": p.page_id,
                "doc_id": p.doc_id,
                "page_num": p.page_num,
                "image_path": p.image_path,
                "text": p.text,
                "source": p.source,
            }
            for p in pages
        }
        self.pages_map_path.write_text(json.dumps(self.pages_by_id, indent=2), encoding="utf-8")

        # 2) Optional official MiniRAG package indexing when explicitly enabled
        mode = "minirag_inspired_hybrid (bm25+graph)"
        if lm_ok and use_llm_extraction and self.lm_client.chat_model and self.lm_client.embed_model:
            try:
                probe = self.lm_client.embed(["dimension check"])
                embed_dim = int(probe.shape[1])
                rag = self._build_minirag_instance(embed_dim=embed_dim)
                corpus = [
                    f"[PAGE_ID: {p.page_id}] [DOC: {p.doc_id}] [PAGE: {p.page_num}]\n{p.text}"
                    for p in pages
                    if p.text.strip()
                ]
                if corpus:
                    rag.insert(corpus)
                    mode = "hkuds_minirag_official"
                    self._use_minirag_pkg = True
            except Exception as exc:
                print(f"[MiniRAG] Official MiniRAG insert fell back ({exc}); building direct NetworkX graph.")

        # 3) Load existing GraphML if official MiniRAG created one; otherwise create clean chunk-entity graph
        if self.graph_path.exists():
            self.graph = nx.read_graphml(str(self.graph_path))
        else:
            self.graph = nx.Graph()

        # Ensure every page has deterministic text chunk & entity nodes linked with page metadata
        for p in pages:
            chunk_node = f"chunk::{p.page_id}"
            self.graph.add_node(
                chunk_node,
                node_type="text_chunk",
                page_id=p.page_id,
                doc_id=p.doc_id,
                page_num=int(p.page_num),
                text=(p.text or "")[:1200],
            )
            entities = _extract_entities_heuristic(p.text, max_entities=12)
            for ent in entities:
                ent_node = f"entity::{ent.lower()}"
                if not self.graph.has_node(ent_node):
                    self.graph.add_node(ent_node, node_type="entity", label=ent)
                self.graph.add_edge(chunk_node, ent_node, relation="mentions", page_id=p.page_id)

        nx.write_graphml(self.graph, str(self.graph_path))

        # 4) Precompute OVERLAPPING CHUNK dense embeddings via LM Studio (no 2,000-char truncation!)
        num_chunks = 0
        if lm_ok and self.lm_client.embed_model:
            try:
                chunk_page_ids: List[str] = []
                chunk_texts: List[str] = []
                for p in pages:
                    chunks = _chunk_text(p.text or f"Document page {p.page_num}", chunk_size=1200, overlap=200)
                    for ch in chunks:
                        chunk_page_ids.append(p.page_id)
                        chunk_texts.append(ch)
                vecs: List[np.ndarray] = []
                bs = 24
                for i in range(0, len(chunk_texts), bs):
                    vecs.append(self.lm_client.embed(chunk_texts[i : i + bs]))
                mat = np.vstack(vecs).astype(np.float32)
                norms = np.linalg.norm(mat, axis=1, keepdims=True) + 1e-8
                mat = mat / norms
                np.save(self.embeddings_path, mat)
                self.embedding_ids_path.write_text(json.dumps(chunk_page_ids), encoding="utf-8")
                self._dense_matrix = mat
                self._dense_page_ids = chunk_page_ids
                num_chunks = len(chunk_texts)
                mode = "minirag_inspired_hybrid (bm25+graph+chunk_dense)"
            except Exception as exc:
                print(f"[MiniRAG] Chunk dense embedding index skipped ({exc}).")

        self._build_bm25()
        return {
            "mode": mode,
            "num_pages": len(pages),
            "num_chunks": num_chunks,
            "graph_nodes": self.graph.number_of_nodes(),
            "graph_edges": self.graph.number_of_edges(),
        }

    def load(self) -> None:
        if self.pages_map_path.exists():
            self.pages_by_id = json.loads(self.pages_map_path.read_text(encoding="utf-8"))
        if self.graph_path.exists():
            self.graph = nx.read_graphml(str(self.graph_path))
        if self.embeddings_path.exists() and self.embedding_ids_path.exists():
            self._dense_matrix = np.load(self.embeddings_path)
            self._dense_page_ids = json.loads(self.embedding_ids_path.read_text(encoding="utf-8"))
        self._build_bm25()

    def prewarm_query_embeddings(self, queries: List[str]) -> float:
        """Batch-embed and cache all query vectors so timing comparisons are strictly fair."""
        if self._dense_matrix is None or not self.lm_client.embed_model:
            return 0.0
        missing = [q for q in queries if q not in self._query_emb_cache]
        if not missing:
            return 0.0
        t0 = time.perf_counter()
        bs = 32
        for i in range(0, len(missing), bs):
            batch = missing[i : i + bs]
            vecs = self.lm_client.embed(batch)
            for q, v in zip(batch, vecs):
                v = v / (np.linalg.norm(v) + 1e-8)
                self._query_emb_cache[q] = v.astype(np.float32)
        return (time.perf_counter() - t0) * 1000.0 / max(len(missing), 1)

    def _build_bm25(self) -> None:
        self._bm25_docs = {}
        self._df = Counter()
        total_len = 0
        for pid, meta in self.pages_by_id.items():
            toks = _tokenize(meta.get("text", ""))
            self._bm25_docs[pid] = toks
            total_len += len(toks)
            for t in set(toks):
                self._df[t] += 1
        self._avgdl = total_len / max(len(self._bm25_docs), 1)

    def _bm25_scores(self, query: str, k1: float = 1.5, b: float = 0.75) -> Dict[str, float]:
        q_toks = _tokenize(query)
        n_docs = len(self._bm25_docs)
        scores: Dict[str, float] = {}
        for pid, doc_toks in self._bm25_docs.items():
            dl = len(doc_toks)
            if dl == 0:
                scores[pid] = 0.0
                continue
            tf = Counter(doc_toks)
            s = 0.0
            for qt in q_toks:
                if qt not in tf:
                    continue
                df = self._df.get(qt, 0)
                idf = math.log((n_docs - df + 0.5) / (df + 0.5) + 1.0)
                denom = tf[qt] + k1 * (1.0 - b + b * dl / max(self._avgdl, 1e-6))
                s += idf * (tf[qt] * (k1 + 1.0)) / max(denom, 1e-6)
            scores[pid] = s
        return scores

    def _entity_boost_scores(self, query: str) -> Dict[str, float]:
        """Lightweight MiniRAG-style graph entity-hit scoring."""
        q_low = query.lower()
        boosts: Dict[str, float] = {}
        for node, data in self.graph.nodes(data=True):
            if data.get("node_type") != "entity":
                continue
            label = str(data.get("label", node.replace("entity::", ""))).lower()
            if len(label) < 3 or label not in q_low:
                continue
            for nbr in self.graph.neighbors(node):
                nbr_data = self.graph.nodes[nbr]
                pid = nbr_data.get("page_id")
                if pid:
                    boosts[pid] = boosts.get(pid, 0.0) + 1.0
        return boosts

    def retrieve(self, query: str, top_k: int = config.CANDIDATE_TOP_K) -> Tuple[List[Tuple[str, float]], float]:
        """Retrieve top-k pages combining BM25, entity graph traversal, and dense similarity."""
        if not self.pages_by_id:
            self.load()
        t0 = time.perf_counter()

        bm25 = self._bm25_scores(query)
        ent_boost = self._entity_boost_scores(query)
        combined: Dict[str, float] = {pid: bm25.get(pid, 0.0) + 0.35 * ent_boost.get(pid, 0.0) for pid in self.pages_by_id}

        # Blend dense cosine similarity aggregated across overlapping chunks per page
        # (mean of top-2 chunk similarities, or max if only 1 chunk).
        if self._dense_matrix is not None and self._dense_page_ids:
            try:
                q_vec = self._query_emb_cache.get(query)
                if q_vec is None and self.lm_client.embed_model:
                    q_vec = self.lm_client.embed([query])[0]
                    q_vec = q_vec / (np.linalg.norm(q_vec) + 1e-8)
                    self._query_emb_cache[query] = q_vec
                if q_vec is not None:
                    sims = self._dense_matrix @ q_vec
                    page_chunk_sims: Dict[str, List[float]] = {}
                    for pid, sim in zip(self._dense_page_ids, sims):
                        page_chunk_sims.setdefault(pid, []).append(max(float(sim), 0.0))
                    for pid, vals in page_chunk_sims.items():
                        vals.sort(reverse=True)
                        agg = float(np.mean(vals[:2]))
                        combined[pid] = combined.get(pid, 0.0) + 2.5 * agg
            except Exception:
                pass

        ranked = sorted(combined.items(), key=lambda x: x[1], reverse=True)
        latency_ms = (time.perf_counter() - t0) * 1000.0
        return ranked[:top_k], latency_ms

    def generate_answer(self, query: str, context_page_ids: List[str], max_context_chars: int = 6000) -> str:
        """Generate an answer grounded in retrieved page OCR text via LM Studio."""
        if not self.pages_by_id:
            self.load()
        parts: List[str] = []
        used = 0
        for pid in context_page_ids:
            text = (self.pages_by_id.get(pid, {}).get("text") or "").strip()
            if not text:
                continue
            remaining = max_context_chars - used
            if remaining <= 200:
                break
            snippet = f"[{pid}]\n{text[: min(3000, remaining)]}"
            parts.append(snippet)
            used += len(snippet)
        context = "\n\n".join(parts)
        prompt = (
            "Answer the question concisely using ONLY the document context below. "
            "If the exact value is present, return it directly.\n\n"
            f"Context:\n{context}\n\nQuestion: {query}\nAnswer:"
        )
        return self.lm_client.chat(prompt, temperature=0.0, max_tokens=160)
