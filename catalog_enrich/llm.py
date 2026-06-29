"""Ask an LLM to pull structured attributes out of a chunk of manual text.

The contract: the model returns ONLY JSON matching SPEC_SCHEMA. We parse it
defensively (strip code fences, find the JSON object) and drop anything that
isn't a known key, so a chatty or malformed reply degrades to a partial record
instead of crashing the pipeline.
"""
from __future__ import annotations

import json
import os
import re

from .schema import SPEC_KEYS, empty_record

PROMPT = """You extract technical specs from one slice of a product manual.

Return ONLY a JSON object with these keys (use null when a value is not present
in THIS text - do not guess, do not pull in outside knowledge):
  product_name, manufacturer, category, mount, sensor, resolution, weight,
  power, interfaces (array of strings), key_specs (object of label: value).

Text:
\"\"\"
{chunk}
\"\"\"
"""


def _coerce(raw: dict) -> dict:
    """Keep only known keys, in schema shape."""
    rec = empty_record()
    for key in SPEC_KEYS:
        if key not in raw or raw[key] is None:
            continue
        val = raw[key]
        if key == "interfaces":
            rec[key] = [str(x) for x in val] if isinstance(val, list) else [str(val)]
        elif key == "key_specs":
            rec[key] = {str(k): str(v) for k, v in val.items()} if isinstance(val, dict) else {}
        else:
            rec[key] = str(val)
    return rec


def parse_json_reply(content: str) -> dict:
    """Pull a JSON object out of a model reply, tolerating fences and prose."""
    text = content.strip()
    text = re.sub(r"^```(?:json)?|```$", "", text, flags=re.MULTILINE).strip()
    if not text.startswith("{"):
        start, end = text.find("{"), text.rfind("}")
        if start == -1 or end == -1:
            raise ValueError("no JSON object in reply")
        text = text[start : end + 1]
    return _coerce(json.loads(text))


def call_anthropic(chunk: str, model: str = "claude-sonnet-4-6") -> str:
    """Real API call. Requires ANTHROPIC_API_KEY. Returns the raw text reply."""
    import anthropic  # lazy import so tests don't need the SDK or a key

    client = anthropic.Anthropic(api_key=os.environ["ANTHROPIC_API_KEY"])
    msg = client.messages.create(
        model=model,
        max_tokens=1024,
        messages=[{"role": "user", "content": PROMPT.format(chunk=chunk)}],
    )
    return msg.content[0].text


def extract_record(chunk: str, caller=call_anthropic) -> dict:
    """Extract one record from one chunk. `caller` is injectable for testing."""
    try:
        return parse_json_reply(caller(chunk))
    except (ValueError, json.JSONDecodeError):
        return empty_record()
