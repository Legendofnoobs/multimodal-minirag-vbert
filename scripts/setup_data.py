"""Prepare a compact ViDoRe benchmark subset + OCR text + eval_queries.json.

Supports:
1. Local ViDoRe parquet shard at data/raw_parquet/tatdqa_0.parquet (fast, reliable curl download)
2. Hugging Face ViDoRe dataset via `datasets` (fallback)
3. Arbitrary local PDFs placed in data/raw_pdfs/ (ingested via PyMuPDF)
"""

from __future__ import annotations

import io
import json
import re
import subprocess
from collections import Counter
from pathlib import Path
from typing import Dict, List

from PIL import Image
from tqdm import tqdm

import config
from src.ingest import PageRecord, ingest_pdfs_dir, save_pages_metadata

MAC_OCR_SRC = config.ROOT_DIR / "scripts" / "mac_ocr.swift"
MAC_OCR_BIN = config.ROOT_DIR / "scripts" / "mac_ocr"
LOCAL_PARQUET = config.DATA_DIR / "raw_parquet" / "tatdqa_0.parquet"
LOCAL_GOLD_JSON = config.DATA_DIR / "raw_parquet" / "tatdqa_dataset_test_gold.json"


def load_gold_answer_map(path: Path = LOCAL_GOLD_JSON) -> Dict[str, str]:
    """Load official human-annotated TAT-DQA test answers keyed by normalized question."""
    if not path.exists():
        return {}
    raw = json.loads(path.read_text(encoding="utf-8"))
    ans_map: Dict[str, str] = {}
    for item in raw:
        for q in item.get("questions", []):
            qt = re.sub(r"\s+", " ", (q.get("question") or "").strip().lower())
            ans = q.get("answer", "")
            scale = q.get("scale", "")
            if isinstance(ans, list):
                ans_str = ", ".join(str(x) for x in ans if x is not None)
            else:
                ans_str = str(ans) if ans is not None else ""
            if scale and ans_str and scale.lower() not in ans_str.lower():
                ans_str = f"{ans_str} {scale}".strip()
            if qt and ans_str:
                ans_map[qt] = ans_str
    return ans_map


def ensure_mac_ocr_binary() -> bool:
    if MAC_OCR_BIN.exists():
        return True
    if not MAC_OCR_SRC.exists():
        return False
    try:
        res = subprocess.run(
            ["swiftc", "-O", str(MAC_OCR_SRC), "-o", str(MAC_OCR_BIN)],
            capture_output=True,
            text=True,
            check=False,
        )
        return res.returncode == 0 and MAC_OCR_BIN.exists()
    except Exception:
        return False


def run_mac_ocr(image_path: Path) -> str:
    res = subprocess.run([str(MAC_OCR_BIN), str(image_path)], capture_output=True, text=True, check=False)
    if res.returncode == 0:
        return (res.stdout or "").strip()
    return ""


def classify_query(query: str) -> str:
    """Tag a query into: text_only | table_chart | multi_hop."""
    q = (query or "").lower()
    table_chart_kw = (
        "table", "chart", "graph", "figure", "fig", "bar", "line", "pie", "row", "column",
        "total", "sum", "percentage", "percent", "%", "highest", "lowest", "axis", "legend",
        "ratio", "price", "cost", "amount", "budget", "revenue", "assets", "liabilities",
        "equity", "income", "expense", "balance", "cash", "margin", "profit", "loss",
        "higher", "lower", "largest", "smallest", "which year", "what year", "how much",
        "how many", "value", "exceed", "sales", "debt", "tax", "earnings", "million", "billion",
        "thousand", "2016", "2017", "2018", "2019", "2020", "2021", "2022",
    )
    multi_hop_kw = (
        "both", "and", "compare", "difference", "between", "change", "increase", "decrease",
        "average", "combined", "more than", "less than", "first and", "which two",
        "from 20", "to 20", "ratio of", "proportion", "percentage change",
    )
    is_mh = sum(1 for kw in multi_hop_kw if kw in q) >= 2 or (
        "change" in q or "difference" in q or "average" in q or "compare" in q or "between" in q
    )
    is_tc = any(kw in q for kw in table_chart_kw)

    if is_mh:
        return "multi_hop"
    if is_tc:
        return "table_chart"
    return "text_only"


def main(max_pages: int = config.MAX_EVAL_PAGES, max_queries: int = 160) -> None:
    pages: List[PageRecord] = []
    eval_queries: List[dict] = []
    source_counts: Counter = Counter()

    # 1) Include any local PDFs in data/raw_pdfs/
    local_pdf_pages = ingest_pdfs_dir()
    if local_pdf_pages:
        print(f"[setup_data] Ingested {len(local_pdf_pages)} pages from local PDFs.")
        pages.extend(local_pdf_pages)
        for p in local_pdf_pages:
            source_counts[p.source] += 1

    # 2) Compile macOS Vision OCR helper (fast, native, zero extra Python deps)
    has_mac_ocr = ensure_mac_ocr_binary()
    print(f"[setup_data] macOS Vision OCR available: {has_mac_ocr}")

    # 3) Load rows from local parquet shard (or fallback to HF datasets)
    rows: List[dict] = []
    if LOCAL_PARQUET.exists():
        import pyarrow.parquet as pq
        print(f"[setup_data] Reading local ViDoRe parquet: {LOCAL_PARQUET}")
        tbl = pq.read_table(str(LOCAL_PARQUET))
        for i in range(tbl.num_rows):
            rows.append({c: tbl[c][i].as_py() for c in tbl.column_names})
    else:
        from datasets import load_dataset
        print(f"[setup_data] Loading Hugging Face dataset: {config.VIDORE_DATASET_NAME}")
        ds = load_dataset(config.VIDORE_DATASET_NAME, split="test")
        rows = [ds[i] for i in range(len(ds))]

    print(f"[setup_data] Total raw rows available: {len(rows)}")

    seen_docs: Dict[str, str] = {}
    config.PAGE_IMAGES_DIR.mkdir(parents=True, exist_ok=True)
    ocr_cache_path = config.DATA_DIR / "ocr_cache.json"
    ocr_cache: Dict[str, str] = json.loads(ocr_cache_path.read_text(encoding="utf-8")) if ocr_cache_path.exists() else {}

    gold_map = load_gold_answer_map()
    if gold_map:
        print(f"[setup_data] Loaded {len(gold_map)} official gold answers from {LOCAL_GOLD_JSON}")

    for idx, row in enumerate(tqdm(rows, desc="Preparing pages & queries")):
        raw_doc_id = str(row.get("image_filename") or row.get("docId") or row.get("doc_id") or f"vidore_{idx:04d}")
        page_str = str(row.get("page") or "1")
        doc_key = f"{Path(raw_doc_id).stem}_p{page_str}"

        if doc_key not in seen_docs:
            if len(seen_docs) >= max_pages:
                continue
            page_num = len(seen_docs) + 1
            page_id = f"vidore_p{page_num:03d}"
            img_path = config.PAGE_IMAGES_DIR / f"{page_id}.png"

            if not img_path.exists():
                img_obj = row.get("image")
                if isinstance(img_obj, dict) and img_obj.get("bytes") is not None:
                    img = Image.open(io.BytesIO(img_obj["bytes"])).convert("RGB")
                elif isinstance(img_obj, Image.Image):
                    img = img_obj.convert("RGB")
                else:
                    continue
                img.save(img_path, format="PNG")

            # Extract text (bundled -> cache -> macOS Vision OCR -> metadata fallback)
            text = ""
            src = ""
            for field in ("text", "ocr", "ocr_text", "page_text", "document_text", "context"):
                val = row.get(field)
                if isinstance(val, str) and val.strip():
                    text, src = val.strip(), f"vidore_{field}"
                    break
            if not text and page_id in ocr_cache:
                text, src = ocr_cache[page_id], "macos_vision_ocr"
            if not text and has_mac_ocr:
                ocr_txt = run_mac_ocr(img_path)
                if ocr_txt:
                    text, src = ocr_txt, "macos_vision_ocr"
                    ocr_cache[page_id] = ocr_txt
            if not text:
                text = f"doc: {doc_key} page: {page_str}"
                src = "vidore_metadata_only"

            source_counts[src] += 1
            pages.append(
                PageRecord(
                    page_id=page_id,
                    doc_id=Path(raw_doc_id).stem,
                    page_num=page_num,
                    image_path=str(img_path),
                    text=text,
                    source=src,
                )
            )
            seen_docs[doc_key] = page_id

        page_id = seen_docs[doc_key]
        query = (row.get("query") or row.get("question") or "").strip()
        answer = row.get("answer")
        answer_str = str(answer[0]) if isinstance(answer, list) and answer else str(answer or "")
        if not answer_str and gold_map:
            norm_q = re.sub(r"\s+", " ", query.strip().lower())
            answer_str = gold_map.get(norm_q, "")

        if query and len(eval_queries) < max_queries:
            eval_queries.append(
                {
                    "id": f"q{len(eval_queries) + 1:03d}",
                    "query": query,
                    "answer": answer_str,
                    "relevant_page_ids": [page_id],
                    "category": classify_query(query),
                }
            )

    ocr_cache_path.write_text(json.dumps(ocr_cache, indent=2), encoding="utf-8")
    save_pages_metadata(pages, config.PAGES_META_PATH)
    config.EVAL_QUERIES_PATH.write_text(json.dumps(eval_queries, indent=2), encoding="utf-8")

    cat_counts = Counter(q["category"] for q in eval_queries)
    print(f"\n[setup_data] Saved {len(pages)} pages to {config.PAGES_META_PATH}")
    print(f"[setup_data] Text sources used: {dict(source_counts)}")
    print(f"[setup_data] Saved {len(eval_queries)} queries to {config.EVAL_QUERIES_PATH}")
    print(f"[setup_data] Query category breakdown: {dict(cat_counts)}")


if __name__ == "__main__":
    main()
