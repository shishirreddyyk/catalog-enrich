"""Command line: enrich a PDF into the catalog, or search the catalog.

    python -m catalog_enrich.cli enrich manual.pdf --db catalog.db
    python -m catalog_enrich.cli search "PL mount camera with SDI out" --db catalog.db
"""
from __future__ import annotations

import argparse
import json
import sys

from . import store
from .extract import extract_text
from .llm import extract_record
from .schema import chunk_text, merge_records


def enrich(pdf_path: str, db_path: str, no_ocr: bool = False) -> dict:
    text = extract_text(pdf_path, ocr=not no_ocr)
    chunks = chunk_text(text)
    records = [extract_record(c.text) for c in chunks]
    record = merge_records(records)
    conn = store.connect(db_path)
    pid = store.save(conn, pdf_path, record)
    conn.close()
    print(f"saved product {pid} from {pdf_path} ({len(chunks)} chunks)")
    return record


def run_search(query: str, db_path: str, top_k: int) -> None:
    conn = store.connect(db_path)
    hits = store.search(conn, query, top_k=top_k)
    conn.close()
    if not hits:
        print("no matches")
        return
    for h in hits:
        name = h.record.get("product_name") or "(unnamed)"
        print(f"[{h.score:.3f}] #{h.product_id} {name}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="catalog-enrich")
    sub = parser.add_subparsers(dest="cmd", required=True)

    e = sub.add_parser("enrich", help="extract specs from a PDF into the catalog")
    e.add_argument("pdf")
    e.add_argument("--db", default="catalog.db")
    e.add_argument("--no-ocr", action="store_true")
    e.add_argument("--print", action="store_true", help="print the record JSON")

    s = sub.add_parser("search", help="semantic search over the catalog")
    s.add_argument("query")
    s.add_argument("--db", default="catalog.db")
    s.add_argument("--top-k", type=int, default=5)

    args = parser.parse_args(argv)
    if args.cmd == "enrich":
        record = enrich(args.pdf, args.db, no_ocr=args.no_ocr)
        if args.print:
            print(json.dumps(record, indent=2))
    elif args.cmd == "search":
        run_search(args.query, args.db, args.top_k)
    return 0


if __name__ == "__main__":
    sys.exit(main())
