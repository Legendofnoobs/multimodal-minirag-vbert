"""Option 2: Visual-Anchored Entity Graph extending the chunk-entity NetworkX graph.

Decouples **candidate pool expansion** from **text scoring**:
- Raw MiniRAG text scores are NEVER overwritten or boosted by noisy 2-hop entity hubs.
- Graph traversal is used strictly to expand the coarse candidate set beyond top-core_k
  raw text hits before ColModernVBERT MaxSim reranking.
"""

from __future__ import annotations

import json
import pickle
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import networkx as nx

import config
from src.ingest import PageRecord
from src.minirag_baseline import MiniRAGRetriever


def visual_node_id(page_id: str) -> str:
    return f"visual::{page_id}"


class VisualAnchoredGraph:
    """Extends the NetworkX chunk-entity graph with PageVisualNode vertices and page edges."""

    def __init__(self, graph: Optional[nx.Graph] = None) -> None:
        self.graph: nx.Graph = graph if graph is not None else nx.Graph()

    def build_from_minirag(
        self,
        minirag_graph: nx.Graph,
        pages: List[PageRecord],
        add_adjacent_edges: bool = config.ADJACENT_PAGE_EDGES,
    ) -> dict:
        """Attach PageVisualNode nodes to chunks and entities on the same page (+ optional ±1 edges)."""
        g = minirag_graph.copy()
        pages_by_doc: Dict[str, List[PageRecord]] = defaultdict(list)

        for p in pages:
            vnode = visual_node_id(p.page_id)
            g.add_node(
                vnode,
                node_type="PageVisualNode",
                page_id=p.page_id,
                doc_id=p.doc_id,
                page_num=int(p.page_num),
                image_path=p.image_path,
            )
            pages_by_doc[p.doc_id].append(p)

        same_page_edges = 0
        for node, data in list(g.nodes(data=True)):
            if data.get("node_type") == "PageVisualNode":
                continue
            pid = data.get("page_id")
            if pid and g.has_node(visual_node_id(pid)):
                g.add_edge(node, visual_node_id(pid), relation="anchored_to_page", weight=1.0)
                same_page_edges += 1
                if data.get("node_type") == "text_chunk":
                    for nbr in list(g.neighbors(node)):
                        if g.nodes[nbr].get("node_type") == "entity":
                            if not g.has_edge(nbr, visual_node_id(pid)):
                                g.add_edge(nbr, visual_node_id(pid), relation="entity_on_page", weight=0.8)
                                same_page_edges += 1

        # Optional adjacent ±1 page visual edges for multi-page documents only
        adjacent_edges = 0
        if add_adjacent_edges:
            for doc_id, doc_pages in pages_by_doc.items():
                if len(doc_pages) < 2:
                    continue
                doc_pages_sorted = sorted(doc_pages, key=lambda x: x.page_num)
                for a, b in zip(doc_pages_sorted, doc_pages_sorted[1:]):
                    if b.page_num - a.page_num == 1:
                        va, vb = visual_node_id(a.page_id), visual_node_id(b.page_id)
                        g.add_edge(va, vb, relation="adjacent_page", weight=0.5)
                        adjacent_edges += 1

        self.graph = g
        num_visual = sum(1 for _, d in g.nodes(data=True) if d.get("node_type") == "PageVisualNode")
        if adjacent_edges == 0:
            print("[VisualGraph] Note: adjacent_edges=0 (corpus has 1 sampled page per doc_id); using same-page anchored_to_page + entity_on_page edges.")
        return {
            "total_nodes": g.number_of_nodes(),
            "total_edges": g.number_of_edges(),
            "visual_nodes": num_visual,
            "same_page_edges": same_page_edges,
            "adjacent_edges": adjacent_edges,
        }

    def save(
        self,
        pkl_path: Path = config.VISUAL_GRAPH_PATH,
        stats_path: Path = config.VISUAL_GRAPH_JSON_PATH,
        stats: Optional[dict] = None,
    ) -> None:
        pkl_path.parent.mkdir(parents=True, exist_ok=True)
        with open(pkl_path, "wb") as f:
            pickle.dump(self.graph, f)
        if stats is not None:
            stats_path.write_text(json.dumps(stats, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, pkl_path: Path = config.VISUAL_GRAPH_PATH) -> "VisualAnchoredGraph":
        with open(pkl_path, "rb") as f:
            g = pickle.load(f)
        return cls(graph=g)

    def get_candidate_pages_from_graph(
        self,
        query: str,
        minirag: MiniRAGRetriever,
        top_k: int = config.CANDIDATE_TOP_K,
        core_k: int = config.CORE_TEXT_TOP_K,
        seed_results: Optional[List[Tuple[str, float]]] = None,
    ) -> Tuple[List[str], Dict[str, float]]:
        """Return (expanded_candidate_page_ids, raw_unmodified_text_scores).

        Raw MiniRAG text scores are preserved untouched for downstream fusion.
        Graph traversal ONLY appends up to (top_k - core_k) neighbor candidate IDs
        ranked by how many seed entities/adjacent edges point to them.
        """
        if seed_results is None:
            seed_results, _ = minirag.retrieve(query, top_k=max(top_k, core_k))

        raw_scores: Dict[str, float] = {pid: float(score) for pid, score in seed_results}
        core_ids = [pid for pid, _ in seed_results[:core_k]]
        candidate_set = set(core_ids)

        # Score graph-discovered neighbors strictly for candidate-pool expansion (NOT text fusion)
        neighbor_votes: Dict[str, float] = defaultdict(float)
        for rank, pid in enumerate(core_ids):
            vnode = visual_node_id(pid)
            if not self.graph.has_node(vnode):
                continue
            rank_weight = 1.0 / (1.0 + 0.15 * rank)
            for nbr in self.graph.neighbors(vnode):
                ndata = self.graph.nodes[nbr]
                if ndata.get("node_type") == "PageVisualNode":
                    adj_pid = ndata.get("page_id")
                    if adj_pid and adj_pid not in candidate_set:
                        neighbor_votes[adj_pid] += 1.0 * rank_weight
                elif ndata.get("node_type") == "entity":
                    # Down-weight high-degree generic entities by 1 / degree
                    deg = max(self.graph.degree(nbr), 1)
                    if deg > 20:
                        continue
                    ent_weight = rank_weight / deg
                    for enbr in self.graph.neighbors(nbr):
                        edata = self.graph.nodes[enbr]
                        if edata.get("node_type") == "PageVisualNode":
                            other_pid = edata.get("page_id")
                            if other_pid and other_pid not in candidate_set:
                                neighbor_votes[other_pid] += ent_weight

        # Append top graph-linked neighbors up to top_k
        remaining_slots = max(0, top_k - len(core_ids))
        expanded_neighbors = [
            pid for pid, _ in sorted(neighbor_votes.items(), key=lambda x: x[1], reverse=True)[:remaining_slots]
        ]
        candidate_ids = core_ids + expanded_neighbors

        # Backfill any remaining slots from lower-ranked raw text results (still untouched scores)
        if len(candidate_ids) < top_k:
            for pid, _ in seed_results[core_k:]:
                if pid not in candidate_set and pid not in expanded_neighbors:
                    candidate_ids.append(pid)
                if len(candidate_ids) >= top_k:
                    break

        return candidate_ids, raw_scores
