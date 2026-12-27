"""End-to-end ablation evaluation across all 8 variants with fair latency & bootstrap CIs."""

from __future__ import annotations

import json
import math
import pickle
import random
import re
import time
from collections import Counter, defaultdict
from typing import Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd
from tqdm import tqdm

import config
from src.hybrid_pipeline import HybridMultimodalPipeline
from src.ingest import load_pages_metadata
from src.lmstudio_client import LMStudioClient
from src.minirag_baseline import MiniRAGRetriever
from src.token_pooling import get_index_size_mb
from src.vbert_baseline import ModernVBERTRetriever
from src.visual_graph import VisualAnchoredGraph


def recall_at_k(ranked_ids: Sequence[str], relevant: set[str], k: int) -> float:
    return 1.0 if any(pid in relevant for pid in ranked_ids[:k]) else 0.0


def mrr_at_k(ranked_ids: Sequence[str], relevant: set[str], k: int = 10) -> float:
    for rank, pid in enumerate(ranked_ids[:k], start=1):
        if pid in relevant:
            return 1.0 / rank
    return 0.0


def ndcg_at_k(ranked_ids: Sequence[str], relevant: set[str], k: int = 10) -> float:
    dcg = 0.0
    for rank, pid in enumerate(ranked_ids[:k], start=1):
        if pid in relevant:
            dcg += 1.0 / math.log2(rank + 1)
    ideal_hits = min(len(relevant), k)
    idcg = sum(1.0 / math.log2(r + 1) for r in range(1, ideal_hits + 1))
    return dcg / idcg if idcg > 0 else 0.0


def bootstrap_ci(values: Sequence[float], n_resamples: int = 1000, seed: int = 42) -> Tuple[float, float]:
    """Return 95% bootstrap confidence interval (low, high) for the sample mean."""
    arr = np.asarray(values, dtype=np.float64)
    if len(arr) == 0:
        return (0.0, 0.0)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(arr), size=(n_resamples, len(arr)))
    means = arr[idx].mean(axis=1)
    return (round(float(np.percentile(means, 2.5)), 4), round(float(np.percentile(means, 97.5)), 4))


def token_f1(pred: str, gold: str) -> float:
    p_toks = re.findall(r"[a-z0-9]+", (pred or "").lower())
    g_toks = re.findall(r"[a-z0-9]+", (gold or "").lower())
    if not p_toks or not g_toks:
        return 1.0 if p_toks == g_toks else 0.0
    common = Counter(p_toks) & Counter(g_toks)
    num_same = sum(common.values())
    if num_same == 0:
        return 0.0
    prec = num_same / len(p_toks)
    rec = num_same / len(g_toks)
    return 2 * prec * rec / (prec + rec)


def llm_judge_correct(client: LMStudioClient, query: str, gold: str, pred: str) -> float:
    prompt = (
        "Decide if the predicted answer correctly answers the question compared to the reference answer. "
        "Reply ONLY with YES or NO.\n\n"
        f"Question: {query}\nReference: {gold}\nPredicted: {pred}\nVerdict:"
    )
    try:
        out = client.chat(prompt, temperature=0.0, max_tokens=8).upper()
        return 1.0 if "YES" in out else 0.0
    except Exception:
        return 0.0


def stratified_sample_queries(queries: List[dict], max_total: int = config.MAX_GEN_EVAL_QUERIES, seed: int = 42) -> List[dict]:
    """Select a stratified subset across categories with fixed seed=42."""
    rng = random.Random(seed)
    by_cat: Dict[str, List[dict]] = defaultdict(list)
    for q in queries:
        if q.get("answer"):
            by_cat[q.get("category", "text_only")].append(q)
    for cat in by_cat:
        rng.shuffle(by_cat[cat])

    cats = sorted(by_cat.keys())
    per_cat = max_total // max(len(cats), 1)
    selected: List[dict] = []
    leftovers: List[dict] = []
    for cat in cats:
        selected.extend(by_cat[cat][:per_cat])
        leftovers.extend(by_cat[cat][per_cat:])
    if len(selected) < max_total:
        rng.shuffle(leftovers)
        selected.extend(leftovers[: max_total - len(selected)])
    return selected[:max_total]


def ensure_indices_built(pages, minirag: MiniRAGRetriever, vbert: ModernVBERTRetriever) -> VisualAnchoredGraph:
    if not minirag.pages_map_path.exists() or not minirag.graph_path.exists() or not minirag.embeddings_path.exists():
        print("[eval] Building MiniRAG-inspired chunk-dense + graph index ...")
        stats = minirag.build_index(pages, use_llm_extraction=False)
        print(f"[eval] Text index built: {stats}")
    else:
        minirag.load()

    if not config.VISUAL_GRAPH_PATH.exists():
        print("[eval] Building Option 2 Visual-Anchored Entity Graph ...")
        vg = VisualAnchoredGraph()
        vg_stats = vg.build_from_minirag(minirag.graph, pages, add_adjacent_edges=config.ADJACENT_PAGE_EDGES)
        vg.save(stats=vg_stats)
        print(f"[eval] Visual graph stats: {vg_stats}")
    else:
        vg = VisualAnchoredGraph.load()

    idx_1x = config.VISUAL_INDEX_DIR / "pool_1x" / "embeddings.pt"
    if not idx_1x.exists():
        print("[eval] Building ModernVBERT 1x / 2x / 4x visual indices ...")
        pool_stats = vbert.build_and_save_indices(pages)
        print(f"[eval] Visual pooling stats: {json.dumps(pool_stats, indent=2)}")
    else:
        for f in (1, 2, 4):
            vbert.load_index(f)

    return vg


def df_to_markdown(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    header = "| " + " | ".join(cols) + " |"
    sep = "| " + " | ".join(["---"] * len(cols)) + " |"
    rows = []
    for _, row in df.iterrows():
        vals = [f"{v:.4f}" if isinstance(v, float) else str(v) for v in row.tolist()]
        rows.append("| " + " | ".join(vals) + " |")
    return "\n".join([header, sep] + rows) + "\n"


def main() -> None:
    pages = load_pages_metadata()
    queries = json.loads(config.EVAL_QUERIES_PATH.read_text(encoding="utf-8"))
    print(f"[eval] Loaded {len(pages)} pages and {len(queries)} evaluation queries.")
    print(f"[eval] MaxSim scoring device (uniform across ALL variants): {config.MAXSIM_DEVICE}")

    lm_client = LMStudioClient()
    lm_ready = lm_client.is_available()
    if lm_ready:
        lm_client.auto_configure(save_to_env=False)
        print(f"[eval] LM Studio ready: chat={lm_client.chat_model}, embed={lm_client.embed_model}")
    else:
        print("[eval] LM Studio not reachable; generation metrics (Token F1 / LLM Judge) will be marked N/A.")

    minirag = MiniRAGRetriever(lm_client=lm_client)
    vbert = ModernVBERTRetriever()
    vg = ensure_indices_built(pages, minirag, vbert)

    # Load optional balanced LogReg gate & out-of-fold probabilities (ZERO leakage)
    logreg_gate = None
    logreg_oof: Dict[str, float] = {}
    lr_path = config.ARTIFACTS_DIR / "logreg_gate.pkl"
    oof_path = config.ARTIFACTS_DIR / "logreg_oof_probs.json"
    if lr_path.exists():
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

    # ---- FIX 4: Strictly fair pre-warming BEFORE timing any variant ----
    query_texts = [q["query"] for q in queries]
    if lm_ready and lm_client.embed_model:
        avg_t_enc_ms = minirag.prewarm_query_embeddings(query_texts)
        print(f"[eval] Pre-warmed LM Studio query embeddings (avg batch embed: {avg_t_enc_ms:.2f} ms/query)")

    print("[eval] Pre-encoding & timing queries with ModernVBERT (mps, warm-up + median of 3 passes) ...")
    # Warm-up pass discarding the first 2 queries so MPS kernel compilation never skews timings
    for wq in queries[:2]:
        vbert.encode_query(wq["query"])
    vbert._query_cache.clear()

    pass_times: Dict[str, List[float]] = {q["query"]: [] for q in queries}
    for _pass in range(3):
        vbert._query_cache.clear()
        for q in tqdm(queries, desc=f"Query encode pass {_pass + 1}/3"):
            t0 = time.perf_counter()
            vbert.encode_query(q["query"])
            pass_times[q["query"]].append((time.perf_counter() - t0) * 1000.0)
    v_enc_times: Dict[str, float] = {
        qt: float(np.median(vals)) for qt, vals in pass_times.items()
    }
    mean_v_enc_ms = float(np.mean(list(v_enc_times.values())))
    print(f"[eval] Mean ModernVBERT query-encode time on {vbert.device} (median/query over 3 passes): {mean_v_enc_ms:.2f} ms/query")

    # ---- FIX 5: Stratified GenEval sample (equal parts across categories, seed=42) ----
    gen_subset = stratified_sample_queries(queries, max_total=config.MAX_GEN_EVAL_QUERIES, seed=42)
    gen_cat_counts = Counter(q.get("category", "text_only") for q in gen_subset)
    print(f"[eval] Stratified GenEval sample: n={len(gen_subset)}, categories={dict(gen_cat_counts)}")

    # Persistent zero-trade-off cache keyed by (chat_model, query, ordered top_pids, gold_answer, max_chars=6000)
    gen_cache_path = config.ARTIFACTS_DIR / "geneval_cache.json"
    gen_cache: Dict[str, dict] = {}
    if gen_cache_path.exists():
        try:
            gen_cache = json.loads(gen_cache_path.read_text(encoding="utf-8"))
        except Exception:
            gen_cache = {}
    cache_hits = 0
    cache_misses = 0

    global_idx_mb = round((len(pages) * 128 * 2) / (1024 * 1024), 3)  # ~0.049 MB for 200 pages (float16)
    size_map = {
        "minirag_only": 0.0,
        "modernvbert_only": get_index_size_mb(1),
        "naive_rrf": get_index_size_mb(1),
        "plus_visual_graph": get_index_size_mb(1),
        "plus_adaptive_gate": get_index_size_mb(1) + global_idx_mb,
        "plus_logreg_gate": get_index_size_mb(1) + global_idx_mb,
        "full_system_2x": get_index_size_mb(2) + global_idx_mb,
        "full_system_4x": get_index_size_mb(4) + global_idx_mb,
    }

    summary_rows = []
    category_rows = []
    raw_dump: Dict[str, list] = {}
    ci_report: Dict[str, dict] = {}

    for variant in HybridMultimodalPipeline.SUPPORTED_VARIANTS:
        r1s, r5s, mrrs, ndcgs = [], [], [], []
        t_score_ms_list, v_total_ms_list, total_ms_list = [], [], []
        skips, alphas = [], []
        cat_buckets = defaultdict(lambda: {"r1": [], "r5": [], "mrr": [], "ndcg": [], "lat": [], "skip": []})
        raw_dump[variant] = []

        for q in tqdm(queries, desc=f"Eval [{variant}]"):
            relevant = set(q["relevant_page_ids"])
            cat = q.get("category", "text_only")
            rr = pipeline.retrieve(q["query"], variant=variant, top_k=config.FINAL_TOP_K, query_id=q["id"])
            ranked = [pid for pid, _ in rr.results]

            r1 = recall_at_k(ranked, relevant, 1)
            r5 = recall_at_k(ranked, relevant, 5)
            mrr = mrr_at_k(ranked, relevant, 10)
            ndcg = ndcg_at_k(ranked, relevant, 10)
            sk = 1.0 if rr.visual_skipped else 0.0

            v_enc_ms = 0.0 if rr.visual_skipped else v_enc_times.get(q["query"], mean_v_enc_ms)
            v_branch_ms = v_enc_ms + rr.visual_score_ms
            tot_ms = rr.text_score_ms + v_branch_ms

            r1s.append(r1); r5s.append(r5); mrrs.append(mrr); ndcgs.append(ndcg)
            t_score_ms_list.append(rr.text_score_ms)
            v_total_ms_list.append(v_branch_ms)
            total_ms_list.append(tot_ms)
            skips.append(sk); alphas.append(rr.alpha)

            b = cat_buckets[cat]
            b["r1"].append(r1); b["r5"].append(r5); b["mrr"].append(mrr); b["ndcg"].append(ndcg)
            b["lat"].append(tot_ms); b["skip"].append(sk)

            raw_dump[variant].append({
                "id": q["id"],
                "category": cat,
                "r1": r1,
                "r5": r5,
                "mrr10": mrr,
                "ndcg10": ndcg,
                "text_score_ms": round(rr.text_score_ms, 3),
                "visual_encode_score_ms": round(v_branch_ms, 3),
                "total_latency_ms": round(tot_ms, 3),
                "visual_skipped": rr.visual_skipped,
                "alpha": rr.alpha,
                "top5": ranked[:5],
            })

        r1_ci = bootstrap_ci(r1s)
        r5_ci = bootstrap_ci(r5s)
        ci_report[variant] = {"Recall@1_95CI": r1_ci, "Recall@5_95CI": r5_ci}

        gen_f1, gen_acc = "N/A", "N/A"
        if lm_ready and lm_client.chat_model:
            f1s, accs = [], []
            for q in tqdm(gen_subset, desc=f"GenEval [{variant}]"):
                rr = pipeline.retrieve(q["query"], variant=variant, top_k=3, query_id=q["id"])
                top_pids = [pid for pid, _ in rr.results]
                cache_key = json.dumps(["ctx6k", lm_client.chat_model, q["query"], top_pids, q["answer"]])
                if cache_key in gen_cache:
                    entry = gen_cache[cache_key]
                    f1 = float(entry["f1"])
                    acc = float(entry["acc"])
                    cache_hits += 1
                else:
                    pred = minirag.generate_answer(q["query"], top_pids, max_context_chars=6000)
                    f1 = token_f1(pred, q["answer"])
                    acc = llm_judge_correct(lm_client, q["query"], q["answer"], pred)
                    gen_cache[cache_key] = {"pred": pred, "f1": round(f1, 4), "acc": acc}
                    gen_cache_path.write_text(json.dumps(gen_cache, indent=2), encoding="utf-8")
                    cache_misses += 1
                f1s.append(f1)
                accs.append(acc)
            if f1s:
                gen_f1 = round(float(np.mean(f1s)), 4)
                gen_acc = round(float(np.mean(accs)), 4)

        summary_rows.append({
            "variant": variant,
            "Recall@1": round(float(np.mean(r1s)), 4),
            "R@1_95CI": f"[{r1_ci[0]:.3f},{r1_ci[1]:.3f}]",
            "Recall@5": round(float(np.mean(r5s)), 4),
            "R@5_95CI": f"[{r5_ci[0]:.3f},{r5_ci[1]:.3f}]",
            "MRR@10": round(float(np.mean(mrrs)), 4),
            "NDCG@10": round(float(np.mean(ndcgs)), 4),
            "Text_Score_ms": round(float(np.mean(t_score_ms_list)), 2),
            "Visual_Encode_Score_ms": round(float(np.mean(v_total_ms_list)), 2),
            "Total_Latency_ms": round(float(np.mean(total_ms_list)), 2),
            "Skip_Rate_%": round(float(np.mean(skips) * 100.0), 1),
            "Visual_Index_MB": round(float(size_map[variant]), 2),
            "Token_F1": gen_f1,
            "LLM_Judge_Acc": gen_acc,
        })

        for cat, b in sorted(cat_buckets.items()):
            category_rows.append({
                "variant": variant,
                "category": cat,
                "n": len(b["r1"]),
                "Recall@1": round(float(np.mean(b["r1"])), 4),
                "Recall@5": round(float(np.mean(b["r5"])), 4),
                "MRR@10": round(float(np.mean(b["mrr"])), 4),
                "NDCG@10": round(float(np.mean(b["ndcg"])), 4),
                "Total_Latency_ms": round(float(np.mean(b["lat"])), 2),
                "Skip_Rate_%": round(float(np.mean(b["skip"]) * 100.0), 1),
            })

    summary_df = pd.DataFrame(summary_rows)
    cat_df = pd.DataFrame(category_rows)

    config.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    summary_df.to_csv(config.RESULTS_DIR / "ablation_table.csv", index=False)
    cat_df.to_csv(config.RESULTS_DIR / "category_breakdown.csv", index=False)
    (config.RESULTS_DIR / "raw_eval_results.json").write_text(json.dumps(raw_dump, indent=2), encoding="utf-8")
    (config.RESULTS_DIR / "bootstrap_ci.json").write_text(json.dumps(ci_report, indent=2), encoding="utf-8")

    note = (
        "> Note: `minirag_only` uses `minirag_inspired_hybrid (bm25+graph+chunk_dense)` "
        "(overlapping 1200-char chunks, 200 overlap, mean top-2 chunk cosine sim) — NOT official "
        "`HKUDS/MiniRAG` LLM entity extraction. All MaxSim scoring ran uniformly on "
        f"`{config.MAXSIM_DEVICE}` with pre-warmed query caches. `GenEval` ran on a stratified "
        f"sample of `n={len(gen_subset)}` ({dict(gen_cat_counts)}) with `max_context_chars=6000`.\n\n"
    )
    md_text = "# Ablation Results\n\n" + note + df_to_markdown(summary_df) + "\n## Breakdown by Query Category\n\n" + df_to_markdown(cat_df)
    (config.RESULTS_DIR / "ablation_table.md").write_text(md_text, encoding="utf-8")
    if lm_ready and lm_client.chat_model:
        print(f"[eval] GenEval cache: {cache_hits} hits, {cache_misses} misses")
    print("\n" + md_text)


if __name__ == "__main__":
    main()
