"""Chunking and the target schema for a gear spec record.

The schema is deliberately small and flat - that is what an LLM fills reliably
and what a downstream catalog actually needs. Anything the model can't find
should come back null, not be invented.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

# The exact shape we ask the model to return. Keep this in sync with the
# prompt in llm.py - the model is told to emit JSON matching these keys.
SPEC_SCHEMA: dict = {
    "product_name": "str | null",
    "manufacturer": "str | null",
    "category": "str | null",          # e.g. cinema camera, lens, monitor
    "mount": "str | null",             # e.g. EF, PL, E-mount
    "sensor": "str | null",
    "resolution": "str | null",
    "weight": "str | null",
    "power": "str | null",
    "interfaces": "list[str]",         # SDI, HDMI, XLR, USB-C ...
    "key_specs": "dict[str, str]",     # any other labelled spec it finds
}

SPEC_KEYS = list(SPEC_SCHEMA.keys())


@dataclass
class Chunk:
    index: int
    text: str


def chunk_text(text: str, max_chars: int = 6000, overlap: int = 400) -> list[Chunk]:
    """Split on blank lines, then pack paragraphs up to max_chars with overlap.

    Splitting on paragraph boundaries keeps spec tables from being cut mid-row,
    which is where naive fixed-window chunking loses attributes.
    """
    paras = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    chunks: list[Chunk] = []
    buf = ""
    for para in paras:
        if buf and len(buf) + len(para) + 2 > max_chars:
            chunks.append(Chunk(index=len(chunks), text=buf))
            buf = (buf[-overlap:] + "\n\n" + para) if overlap else para
        else:
            buf = f"{buf}\n\n{para}" if buf else para
    if buf.strip():
        chunks.append(Chunk(index=len(chunks), text=buf))
    return chunks


def empty_record() -> dict:
    """A record with every schema key present and unfilled."""
    rec: dict = {}
    for key, kind in SPEC_SCHEMA.items():
        if kind.startswith("list"):
            rec[key] = []
        elif kind.startswith("dict"):
            rec[key] = {}
        else:
            rec[key] = None
    return rec


def merge_records(records: list[dict]) -> dict:
    """Fold per-chunk extractions into one. First non-null wins for scalars;
    lists and dicts accumulate."""
    out = empty_record()
    for rec in records:
        for key, kind in SPEC_SCHEMA.items():
            val = rec.get(key)
            if val in (None, "", [], {}):
                continue
            if kind.startswith("list"):
                seen = set(out[key])
                for item in val:
                    if item not in seen:
                        out[key].append(item)
                        seen.add(item)
            elif kind.startswith("dict"):
                for k, v in val.items():
                    out[key].setdefault(k, v)
            elif out[key] is None:
                out[key] = val
    return out
