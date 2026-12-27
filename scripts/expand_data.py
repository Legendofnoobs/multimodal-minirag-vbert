"""Expand the existing 80-page TAT-DQA corpus into a 200-page mixed benchmark:
- Keeps existing 80 TAT-DQA pages (vidore_p001..p080) and 160 queries intact
- Adds 40 more unique TAT-DQA pages from tatdqa_1.parquet (vidore_p081..p120) + up to 60 queries
- Adds 80 unique ArXivQA scientific pages from arxivqa_0.parquet (arxiv_p001..p080) + 80 queries
Total: 200 pages, ~300 queries, all with real macOS Vision OCR text & gold answers.
"""

from __future__ import annotations

import ast
import io
import json
import re
from collections import Counter
from pathlib import Path
from typing import Dict, List

import pyarrow.parquet as pq
from PIL import Image
from tqdm import tqdm

import config
from scripts.setup_data import classify_query, ensure_mac_ocr_binary, load_gold_answer_map, run_mac_ocr
from src.ingest import PageRecord, load_pages_metadata, save_pages_metadata

TATDQA_1 = config.DATA_DIR / "raw_parquet" / "tatdqa_1.parquet"
ARXIVQA_0 = config.DATA_DIR / "raw_parquet" / "arxivqa_0.parquet"


def resolve_arxiv_answer(options_raw, answer_letter: str) -> str:
    """Turn ArXivQA multiple-choice letter ('C') into the actual answer text when possible."""
    letter = (answer_letter or "").strip()
    if not options_raw or not letter:
        return letter
    opts: List[str] = []
    if isinstance(options_raw, list):
        opts = [str(o) for o in options_raw]
    elif isinstance(options_raw, str):
        try:
            parsed = ast.literal_eval(options_raw)
            if isinstance(parsed, list):
                opts = [str(o) for o in parsed]
        except Exception:
            opts = []
    for o in opts:
        if re.match(rf"^{re.escape(letter)}[\.\)\s:]", o.strip(), re.IGNORECASE):
            return o.strip()
    return letter


def main(extra_tatdqa_pages: int = 40, extra_tatdqa_queries: int = 60,
         arxiv_pages: int = 80, arxiv_queries: int = 80) -> None:
    has_ocr = ensure_mac_ocr_binary()
    print(f"[expand_data] macOS Vision OCR available: {has_ocr}")

    ocr_cache_path = config.DATA_DIR / "ocr_cache.json"
    ocr_cache: Dict[str, str] = json.loads(ocr_cache_path.read_text(encoding="utf-8")) if ocr_cache_path.exists() else {}

    pages: List[PageRecord] = load_pages_metadata(config.PAGES_META_PATH)
    # Keep only the original 80 vidore pages if re-run, to stay idempotent
    pages = [p for p in pages if p.page_id.startswith("vidore_p") and int(p.page_id.split("_p")[1]) <= 80]

    queries: List[dict] = json.loads(config.EVAL_QUERIES_PATH.read_text(encoding="utf-8"))
    queries = [q for q in queries if q["id"].startswith("q") and q["id"][1:].isdigit() and int(q["id"][1:]) <= 160]

    existing_doc_keys = {f"{p.doc_id}_p{p.page_num}" for p in pages}
    gold_map = load_gold_answer_map()
    print(f"[expand_data] Starting from {len(pages)} pages, {len(queries)} queries (gold map: {len(gold_map)})")

    # ---- Part A: Add 40 TAT-DQA shard 1 pages + 60 queries ----
    if TATDQA_1.exists():
        tbl = pq.read_table(str(TATDQA_1))
        added_pages = 0
        added_queries = 0
        seen_t1: Dict[str, str] = {}
        for i in tqdm(range(tbl.num_rows), desc="Adding tatdqa_1"):
            if added_pages >= extra_tatdqa_pages and added_queries >= extra_tatdqa_queries:
                break
            row = {c: tbl[c][i].as_py() for c in tbl.column_names}
            raw_fn = str(row.get("image_filename") or f"t1_{i:04d}")
            doc_stem = Path(raw_fn).stem
            pnum_str = str(row.get("page") or "1")
            pnum = int(pnum_str) if pnum_str.isdigit() else 1
            dk = f"{doc_stem}_p{pnum}"

            if dk not in seen_t1 and dk not in existing_doc_keys:
                if added_pages >= extra_tatdqa_pages:
                    continue
                idx_num = len(pages) + 1
                page_id = f"vidore_p{idx_num:03d}"
                img_path = config.PAGE_IMAGES_DIR / f"{page_id}.png"
                if not img_path.exists():
                    img_obj = row.get("image")
                    if isinstance(img_obj, dict) and img_obj.get("bytes") is not None:
                        Image.open(io.BytesIO(img_obj["bytes"])).convert("RGB").save(img_path, format="PNG")
                    else:
                        continue
                text = ocr_cache.get(page_id, "")
                if not text and has_ocr:
                    text = run_mac_ocr(img_path)
                    if text:
                        ocr_cache[page_id] = text
                pages.append(PageRecord(page_id=page_id, doc_id=doc_stem, page_num=pnum,
                                        image_path=str(img_path), text=text or f"{doc_stem} p{pnum}",
                                        source="macos_vision_ocr" if text else "metadata"))
                seen_t1[dk] = page_id
                existing_doc_keys.add(dk)
                added_pages += 1

            pid = seen_t1.get(dk)
            q_text = (row.get("query") or "").strip()
            if pid and q_text and added_queries < extra_tatdqa_queries:
                norm_q = re.sub(r"\s+", " ", q_text.lower())
                ans = gold_map.get(norm_q, "")
                queries.append({
                    "id": f"q{len(queries) + 1:03d}",
                    "query": q_text,
                    "answer": ans,
                    "relevant_page_ids": [pid],
                    "category": classify_query(q_text),
                    "dataset": "tatdqa",
                })
                added_queries += 1
        print(f"[expand_data] Added {added_pages} tatdqa_1 pages, {added_queries} queries.")

    # ---- Part B: Add 80 ArXivQA scientific pages + 80 queries ----
    if ARXIVQA_0.exists():
        tbl = pq.read_table(str(ARXIVQA_0))
        added_pages = 0
        added_queries = 0
        seen_ax: Dict[str, str] = {}
        for i in tqdm(range(tbl.num_rows), desc="Adding arxivqa_0"):
            if added_pages >= arxiv_pages and added_queries >= arxiv_queries:
                break
            row = {c: tbl[c][i].as_py() for c in tbl.column_names}
            raw_fn = str(row.get("image_filename") or f"arxiv_{i:04d}")
            stem = Path(raw_fn).stem  # e.g. 1810.10511_2
            # Parse paper id and page num for real multi-page doc_id grouping
            m = re.match(r"^(.+?)_(\d+)$", stem)
            doc_stem = f"arxiv_{m.group(1)}" if m else f"arxiv_{stem}"
            pnum = int(m.group(2)) if m else 1
            dk = f"{doc_stem}_p{pnum}"

            if dk not in seen_ax and dk not in existing_doc_keys:
                if added_pages >= arxiv_pages:
                    continue
                idx_num = added_pages + 1
                page_id = f"arxiv_p{idx_num:03d}"
                img_path = config.PAGE_IMAGES_DIR / f"{page_id}.png"
                if not img_path.exists():
                    img_obj = row.get("image")
                    if isinstance(img_obj, dict) and img_obj.get("bytes") is not None:
                        Image.open(io.BytesIO(img_obj["bytes"])).convert("RGB").save(img_path, format="PNG")
                    else:
                        continue
                text = ocr_cache.get(page_id, "")
                if not text and has_ocr:
                    text = run_mac_ocr(img_path)
                    if text:
                        ocr_cache[page_id] = text
                pages.append(PageRecord(page_id=page_id, doc_id=doc_stem, page_num=pnum,
                                        image_path=str(img_path), text=text or f"{doc_stem} p{pnum}",
                                        source="macos_vision_ocr" if text else "metadata"))
                seen_ax[dk] = page_id
                existing_doc_keys.add(dk)
                added_pages += 1

            pid = seen_ax.get(dk)
            q_text = (row.get("query") or "").strip()
            if pid and q_text and added_queries < arxiv_queries:
                ans = resolve_arxiv_answer(row.get("options"), row.get("answer"))
                queries.append({
                    "id": f"ax{added_queries + 1:03d}",
                    "query": q_text,
                    "answer": ans,
                    "relevant_page_ids": [pid],
                    "category": classify_query(q_text),
                    "dataset": "arxivqa",
                })
                added_queries += 1
        print(f"[expand_data] Added {added_pages} arxivqa_0 pages, {added_queries} queries.")

    # Mark original 160 queries with dataset="tatdqa"
    for q in queries:
        q.setdefault("dataset", "tatdqa")

    ocr_cache_path.write_text(json.dumps(ocr_cache, indent=2), encoding="utf-8")
    save_pages_metadata(pages, config.PAGES_META_PATH)
    config.EVAL_QUERIES_PATH.write_text(json.dumps(queries, indent=2), encoding="utf-8")

    print(f"\n[expand_data] FINAL CORPUS: {len(pages)} pages, {len(queries)} queries")
    print("  Page sources:", dict(Counter(p.source for p in pages)))
    print("  Query datasets:", dict(Counter(q["dataset"] for q in queries)))
    print("  Query categories:", dict(Counter(q["category"] for q in queries)))
    print("  Queries with gold answers:", sum(1 for q in queries if q.get("answer")))


if __name__ == "__main__":
    main()
