"""Lightweight local HTTP server for the HTML Results Dashboard & Live Pipeline Tester.

Uses Python's built-in http.server (zero extra dependencies).
Run with:
    .venv/bin/python app.py
Then open http://localhost:8000
"""

from __future__ import annotations

import json
import mimetypes
import threading
import time
import urllib.parse
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Optional

import pandas as pd

import config
from src.evaluate import llm_judge_correct, mrr_at_k, ndcg_at_k, recall_at_k, token_f1
from src.hybrid_pipeline import HybridMultimodalPipeline
from src.ingest import load_pages_metadata
from src.lmstudio_client import LMStudioClient
from src.minirag_baseline import MiniRAGRetriever
from src.vbert_baseline import ModernVBERTRetriever
from src.visual_graph import VisualAnchoredGraph

WEB_DIR = config.ROOT_DIR / "web"
PORT = 8000

# Lazy singleton state so the server starts instantly and loads ModernVBERT on first query
_STATE_LOCK = threading.Lock()
_STATE: dict = {
    "ready": False,
    "pipeline": None,
    "minirag": None,
    "vbert": None,
    "lm_client": None,
    "queries": [],
    "pages_by_id": {},
}


def get_queries() -> list[dict]:
    if not _STATE["queries"] and config.EVAL_QUERIES_PATH.exists():
        _STATE["queries"] = json.loads(config.EVAL_QUERIES_PATH.read_text(encoding="utf-8"))
    return _STATE["queries"]


def get_pages_by_id() -> dict[str, dict]:
    if not _STATE["pages_by_id"] and config.PAGES_META_PATH.exists():
        pages = load_pages_metadata()
        _STATE["pages_by_id"] = {
            p.page_id: {
                "page_id": p.page_id,
                "doc_id": p.doc_id,
                "page_num": p.page_num,
                "image_url": f"/images/{Path(p.image_path).name}",
                "text_preview": (p.text or "")[:360],
                "source": p.source,
            }
            for p in pages
        }
    return _STATE["pages_by_id"]


def ensure_pipeline() -> None:
    if _STATE["ready"]:
        return
    with _STATE_LOCK:
        if _STATE["ready"]:
            return
        print("[app] Loading MiniRAG-inspired index, Visual-Anchored Graph, LogReg gate, and ModernVBERT indices ...")
        lm_client = LMStudioClient()
        if lm_client.is_available(timeout=1.5):
            lm_client.auto_configure(save_to_env=False)
        minirag = MiniRAGRetriever(lm_client=lm_client)
        minirag.load()
        vg = VisualAnchoredGraph.load()
        vbert = ModernVBERTRetriever()
        for f in (1, 2, 4):
            vbert.load_index(f)

        logreg_gate = None
        logreg_oof = {}
        lr_path = config.ARTIFACTS_DIR / "logreg_gate.pkl"
        oof_path = config.ARTIFACTS_DIR / "logreg_oof_probs.json"
        if lr_path.exists():
            import pickle
            with open(lr_path, "rb") as f:
                logreg_gate = pickle.load(f)
        if oof_path.exists():
            logreg_oof = json.loads(oof_path.read_text(encoding="utf-8"))

        pipeline = HybridMultimodalPipeline(
            minirag=minirag,
            vbert=vbert,
            visual_graph=vg,
            logreg_gate=logreg_gate,
            logreg_oof_probs=logreg_oof,
        )
        _STATE.update({
            "ready": True,
            "pipeline": pipeline,
            "minirag": minirag,
            "vbert": vbert,
            "lm_client": lm_client,
        })
        print("[app] Pipeline ready.")


def run_single_query(
    query: str,
    variant: str,
    gold_pages: list[str],
    gold_answer: str,
    generate_answer: bool,
    top_k: int = 5,
) -> dict:
    ensure_pipeline()
    pipeline: HybridMultimodalPipeline = _STATE["pipeline"]
    minirag: MiniRAGRetriever = _STATE["minirag"]
    vbert: ModernVBERTRetriever = _STATE["vbert"]
    lm_client: LMStudioClient = _STATE["lm_client"]
    pages_by_id = get_pages_by_id()

    # Pre-encode query when needed so reported retrieval latency matches ablation table
    q_encode_ms = 0.0
    if variant != "minirag_only":
        t_enc = time.perf_counter()
        vbert.encode_query(query)
        q_encode_ms = (time.perf_counter() - t_enc) * 1000.0

    rr = pipeline.retrieve(query, variant=variant, top_k=max(top_k, 10))
    ranked_ids = [pid for pid, _ in rr.results]

    hits = []
    relevant = set(gold_pages)
    for rank, (pid, score) in enumerate(rr.results[:top_k], start=1):
        meta = pages_by_id.get(pid, {})
        hits.append({
            "rank": rank,
            "page_id": pid,
            "score": round(float(score), 4),
            "is_relevant": pid in relevant,
            "image_url": meta.get("image_url", ""),
            "doc_id": meta.get("doc_id", ""),
            "page_num": meta.get("page_num", 0),
            "text_preview": meta.get("text_preview", ""),
        })

    metrics = {}
    if relevant:
        metrics = {
            "recall_at_1": recall_at_k(ranked_ids, relevant, 1),
            "recall_at_5": recall_at_k(ranked_ids, relevant, 5),
            "mrr_at_10": round(mrr_at_k(ranked_ids, relevant, 10), 4),
            "ndcg_at_10": round(ndcg_at_k(ranked_ids, relevant, 10), 4),
        }

    gen = {"enabled": False, "answer": "", "gen_ms": 0.0, "token_f1": None, "judge_acc": None, "error": ""}
    if generate_answer:
        gen["enabled"] = True
        if not lm_client.is_available(timeout=1.5) or not lm_client.chat_model:
            gen["error"] = "LM Studio chat server is not reachable at http://localhost:1234/v1."
        else:
            t_gen = time.perf_counter()
            try:
                pred = minirag.generate_answer(query, ranked_ids[:3])
                gen["answer"] = pred
                gen["gen_ms"] = round((time.perf_counter() - t_gen) * 1000.0, 1)
                if gold_answer:
                    gen["token_f1"] = round(token_f1(pred, gold_answer), 4)
                    gen["judge_acc"] = llm_judge_correct(lm_client, query, gold_answer, pred)
            except Exception as exc:
                gen["error"] = str(exc)

    return {
        "variant": variant,
        "query": query,
        "gold_pages": gold_pages,
        "gold_answer": gold_answer,
        "text_score_ms": round(rr.text_score_ms, 2),
        "visual_score_ms": round(rr.visual_score_ms, 2),
        "latency_ms": round(rr.latency_ms, 2),
        "total_latency_ms": round(rr.text_score_ms + (0.0 if rr.visual_skipped else q_encode_ms + rr.visual_score_ms), 2),
        "query_encode_ms": round(q_encode_ms, 2),
        "visual_skipped": rr.visual_skipped,
        "alpha": rr.alpha,
        "num_visual_candidates": rr.num_visual_candidates,
        "metrics": metrics,
        "hits": hits,
        "generation": gen,
    }


class DashboardHandler(BaseHTTPRequestHandler):
    def _send_json(self, payload: dict | list, status: int = 200) -> None:
        raw = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def _send_file(self, path: Path) -> None:
        if not path.exists() or not path.is_file():
            self.send_error(HTTPStatus.NOT_FOUND, "File not found")
            return
        mime, _ = mimetypes.guess_type(str(path))
        data = path.read_bytes()
        self.send_response(200)
        self.send_header("Content-Type", mime or "application/octet-stream")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, format: str, *args) -> None:
        # Keep console output tidy
        pass

    def do_GET(self) -> None:
        parsed = urllib.parse.urlparse(self.path)
        route = parsed.path

        if route in ("/", "/index.html"):
            return self._send_file(WEB_DIR / "index.html")

        if route.startswith("/plots/"):
            name = Path(route).name
            return self._send_file(config.PLOTS_DIR / name)

        if route.startswith("/images/"):
            name = Path(route).name
            return self._send_file(config.PAGE_IMAGES_DIR / name)

        if route == "/api/results":
            summary = []
            categories = []
            pooling = {}
            sum_csv = config.RESULTS_DIR / "ablation_table.csv"
            cat_csv = config.RESULTS_DIR / "category_breakdown.csv"
            pool_json = config.VISUAL_INDEX_DIR / "pooling_stats.json"
            if sum_csv.exists():
                summary = pd.read_csv(sum_csv).fillna("N/A").to_dict(orient="records")
            if cat_csv.exists():
                categories = pd.read_csv(cat_csv).fillna("N/A").to_dict(orient="records")
            if pool_json.exists():
                pooling = json.loads(pool_json.read_text(encoding="utf-8"))

            lm_client = LMStudioClient()
            lm_online = lm_client.is_available(timeout=1.0)
            return self._send_json({
                "summary": summary,
                "categories": categories,
                "pooling": pooling,
                "variants": list(HybridMultimodalPipeline.SUPPORTED_VARIANTS),
                "lm_studio": {
                    "online": lm_online,
                    "chat_model": config.LMSTUDIO_CHAT_MODEL,
                    "embed_model": config.LMSTUDIO_EMBED_MODEL,
                },
                "pipeline_loaded": _STATE["ready"],
                "num_pages": len(get_pages_by_id()),
                "num_queries": len(get_queries()),
            })

        if route == "/api/queries":
            qs = get_queries()
            return self._send_json(qs)

        self.send_error(HTTPStatus.NOT_FOUND, "Unknown route")

    def do_POST(self) -> None:
        parsed = urllib.parse.urlparse(self.path)
        if parsed.path != "/api/query":
            self.send_error(HTTPStatus.NOT_FOUND, "Unknown route")
            return

        length = int(self.headers.get("Content-Length", "0"))
        body = json.loads(self.rfile.read(length).decode("utf-8")) if length > 0 else {}

        query = (body.get("query") or "").strip()
        if not query:
            return self._send_json({"error": "Query cannot be empty."}, status=400)

        variant = body.get("variant") or "full_system_2x"
        compare_variant = body.get("compare_variant") or ""
        generate_answer = bool(body.get("generate_answer", False))
        gold_pages = body.get("gold_pages") or []
        gold_answer = body.get("gold_answer") or ""

        # Auto-match gold metadata if user picked/typed a benchmark query
        if not gold_pages:
            q_low = query.lower()
            for item in get_queries():
                if item["query"].strip().lower() == q_low:
                    gold_pages = item.get("relevant_page_ids", [])
                    gold_answer = gold_answer or item.get("answer", "")
                    break

        try:
            primary = run_single_query(query, variant, gold_pages, gold_answer, generate_answer)
            comparison = None
            if compare_variant and compare_variant in HybridMultimodalPipeline.SUPPORTED_VARIANTS:
                comparison = run_single_query(query, compare_variant, gold_pages, gold_answer, generate_answer)
            return self._send_json({"primary": primary, "comparison": comparison})
        except Exception as exc:
            return self._send_json({"error": str(exc)}, status=500)


def main() -> None:
    server = ThreadingHTTPServer(("127.0.0.1", PORT), DashboardHandler)
    print(f"\nMultimodal MiniRAG + ModernVBERT Dashboard running at: http://localhost:{PORT}")
    print("Press Ctrl+C to stop.\n")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down.")
        server.server_close()


if __name__ == "__main__":
    main()
