"""PDF ingestion via PyMuPDF (fitz): renders 150 DPI PNGs and extracts per-page text."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Optional

import fitz  # PyMuPDF

import config


@dataclass
class PageRecord:
    page_id: str
    doc_id: str
    page_num: int
    image_path: str
    text: str
    source: str  # "pdf" | "vidore_ocr" | "vidore_meta"


def ingest_pdf(
    pdf_path: Path,
    out_img_dir: Path = config.PAGE_IMAGES_DIR,
    dpi: int = config.PDF_DPI,
    doc_id: Optional[str] = None,
) -> list[PageRecord]:
    """Convert a PDF into per-page PNG images and text records."""
    pdf_path = Path(pdf_path)
    doc_id = doc_id or pdf_path.stem
    out_img_dir.mkdir(parents=True, exist_ok=True)

    doc = fitz.open(str(pdf_path))
    records: list[PageRecord] = []
    zoom = dpi / 72.0
    mat = fitz.Matrix(zoom, zoom)

    for idx in range(len(doc)):
        page = doc.load_page(idx)
        page_num = idx + 1
        page_id = f"{doc_id}_p{page_num:03d}"
        img_path = out_img_dir / f"{page_id}.png"

        if not img_path.exists():
            pix = page.get_pixmap(matrix=mat, alpha=False)
            pix.save(str(img_path))

        text = (page.get_text("text") or "").strip()
        records.append(
            PageRecord(
                page_id=page_id,
                doc_id=doc_id,
                page_num=page_num,
                image_path=str(img_path),
                text=text,
                source="pdf",
            )
        )
    doc.close()
    return records


def ingest_pdfs_dir(
    pdf_dir: Path = config.RAW_PDFS_DIR,
    out_img_dir: Path = config.PAGE_IMAGES_DIR,
    dpi: int = config.PDF_DPI,
) -> list[PageRecord]:
    """Ingest all PDFs found inside pdf_dir."""
    records: list[PageRecord] = []
    for pdf_file in sorted(Path(pdf_dir).glob("*.pdf")):
        records.extend(ingest_pdf(pdf_file, out_img_dir=out_img_dir, dpi=dpi))
    return records


def save_pages_metadata(records: list[PageRecord], path: Path = config.PAGES_META_PATH) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps([asdict(r) for r in records], indent=2), encoding="utf-8")


def load_pages_metadata(path: Path = config.PAGES_META_PATH) -> list[PageRecord]:
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    return [PageRecord(**item) for item in raw]


if __name__ == "__main__":
    recs = ingest_pdfs_dir()
    print(f"Ingested {len(recs)} pages from {config.RAW_PDFS_DIR}")
    if recs:
        save_pages_metadata(recs)
        print(f"Saved metadata to {config.PAGES_META_PATH}")
