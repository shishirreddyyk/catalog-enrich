"""Persist enriched records and make them searchable.

SQLite holds the clean structured rows (the "database file" the brief asks for).
A small in-process vector index over each product's text gives semantic search
without standing up a separate service - swap in Chroma/pgvector later if needed.
"""
from __future__ import annotations

import json
import math
import sqlite3
from dataclasses import dataclass

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS products (
    id           INTEGER PRIMARY KEY AUTOINCREMENT,
    source_file  TEXT NOT NULL,
    record_json  TEXT NOT NULL,
    search_text  TEXT NOT NULL
);
"""


def connect(db_path: str = "catalog.db") -> sqlite3.Connection:
    conn = sqlite3.connect(db_path)
    conn.execute(SCHEMA_SQL)
    return conn


def record_to_text(record: dict) -> str:
    """Flatten a record into one searchable string."""
    parts: list[str] = []
    for key, val in record.items():
        if val in (None, "", [], {}):
            continue
        if isinstance(val, list):
            parts.append(f"{key}: {', '.join(map(str, val))}")
        elif isinstance(val, dict):
            parts.extend(f"{k}: {v}" for k, v in val.items())
        else:
            parts.append(f"{key}: {val}")
    return " | ".join(parts)


def save(conn: sqlite3.Connection, source_file: str, record: dict) -> int:
    cur = conn.execute(
        "INSERT INTO products (source_file, record_json, search_text) VALUES (?, ?, ?)",
        (source_file, json.dumps(record), record_to_text(record)),
    )
    conn.commit()
    return cur.lastrowid


# --- tiny bag-of-words vector search (no external embedding call needed) ------
# Good enough to prove semantic-ish ranking in a POC and to unit-test offline.
# Replace _embed with a real embedding API for production-grade recall.

def _embed(text: str) -> dict[str, float]:
    counts: dict[str, float] = {}
    for tok in text.lower().split():
        tok = tok.strip(".,:|()[]")
        if tok:
            counts[tok] = counts.get(tok, 0.0) + 1.0
    return counts


def _cosine(a: dict[str, float], b: dict[str, float]) -> float:
    common = set(a) & set(b)
    dot = sum(a[t] * b[t] for t in common)
    na = math.sqrt(sum(v * v for v in a.values()))
    nb = math.sqrt(sum(v * v for v in b.values()))
    return dot / (na * nb) if na and nb else 0.0


@dataclass
class Hit:
    product_id: int
    score: float
    record: dict


def search(conn: sqlite3.Connection, query: str, top_k: int = 5) -> list[Hit]:
    q = _embed(query)
    rows = conn.execute(
        "SELECT id, record_json, search_text FROM products"
    ).fetchall()
    scored = [
        Hit(pid, _cosine(q, _embed(stext)), json.loads(rjson))
        for pid, rjson, stext in rows
    ]
    scored.sort(key=lambda h: h.score, reverse=True)
    return [h for h in scored if h.score > 0][:top_k]
