"""Offline tests - no API key, no Tesseract. They exercise the parsing,
merging, and search logic that the pipeline's correctness actually hinges on.
"""
import json

from catalog_enrich import store
from catalog_enrich.llm import extract_record, parse_json_reply
from catalog_enrich.schema import chunk_text, empty_record, merge_records


def test_chunk_splits_on_paragraphs_and_packs():
    text = "\n\n".join(f"paragraph number {i} with some words" for i in range(50))
    chunks = chunk_text(text, max_chars=200, overlap=20)
    assert len(chunks) > 1
    assert all(c.text.strip() for c in chunks)
    assert [c.index for c in chunks] == list(range(len(chunks)))


def test_parse_json_strips_code_fences():
    reply = '```json\n{"product_name": "Alexa 35", "interfaces": ["SDI"]}\n```'
    rec = parse_json_reply(reply)
    assert rec["product_name"] == "Alexa 35"
    assert rec["interfaces"] == ["SDI"]


def test_parse_json_finds_object_inside_prose():
    reply = 'Sure! Here is the data: {"manufacturer": "ARRI"} hope that helps'
    assert parse_json_reply(reply)["manufacturer"] == "ARRI"


def test_parse_json_drops_unknown_keys():
    rec = parse_json_reply('{"product_name": "X", "made_up_field": "ignore me"}')
    assert "made_up_field" not in rec
    assert set(rec) == set(empty_record())


def test_extract_record_recovers_from_bad_reply():
    # A non-JSON reply must degrade to an empty record, not raise.
    rec = extract_record("irrelevant", caller=lambda _c: "I cannot help with that")
    assert rec == empty_record()


def test_merge_first_scalar_wins_lists_accumulate():
    a = {**empty_record(), "product_name": "Alexa 35", "interfaces": ["SDI"]}
    b = {**empty_record(), "product_name": "ignored", "interfaces": ["HDMI", "SDI"]}
    merged = merge_records([a, b])
    assert merged["product_name"] == "Alexa 35"          # first non-null wins
    assert merged["interfaces"] == ["SDI", "HDMI"]       # union, order kept


def test_merge_key_specs_accumulate():
    a = {**empty_record(), "key_specs": {"dynamic_range": "17 stops"}}
    b = {**empty_record(), "key_specs": {"iso": "800"}}
    merged = merge_records([a, b])
    assert merged["key_specs"] == {"dynamic_range": "17 stops", "iso": "800"}


def test_store_roundtrip_and_search(tmp_path):
    db = str(tmp_path / "t.db")
    conn = store.connect(db)
    store.save(conn, "alexa.pdf", {**empty_record(),
               "product_name": "Alexa 35", "mount": "PL",
               "interfaces": ["SDI", "XLR"]})
    store.save(conn, "red.pdf", {**empty_record(),
               "product_name": "Komodo", "mount": "RF",
               "interfaces": ["HDMI"]})
    hits = store.search(conn, "PL mount camera with SDI", top_k=5)
    conn.close()
    assert hits, "expected at least one hit"
    assert hits[0].record["product_name"] == "Alexa 35"


def test_record_to_text_skips_empties():
    text = store.record_to_text({**empty_record(), "product_name": "Y"})
    assert "product_name: Y" in text
    assert "null" not in text and "None" not in text


def test_extract_record_with_realistic_fake_caller():
    def fake(_chunk):
        return json.dumps({"product_name": "FX9", "manufacturer": "Sony",
                           "interfaces": ["XLR", "SDI"]})
    rec = extract_record("...", caller=fake)
    assert rec["manufacturer"] == "Sony"
    assert rec["interfaces"] == ["XLR", "SDI"]
