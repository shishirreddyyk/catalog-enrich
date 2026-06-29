# catalog-enrich

Turn a chaotic, text-heavy gear PDF (camera manuals, spec sheets) into a clean,
searchable spec database. Built for the kind of catalog-enrichment work a film
and video retailer actually has to do: messy manufacturer PDFs in, structured
JSON and semantic search out.

## Pipeline

```
PDF  ->  text extraction (pdfplumber)         # text-layer pages
     ->  OCR fallback (pytesseract)           # scanned pages with no text
     ->  paragraph-aware chunking
     ->  LLM structured extraction (JSON)     # fill a fixed schema, null if absent
     ->  merge chunk records into one product
     ->  SQLite (clean rows) + vector search  # the searchable database file
```

The extraction schema is small and flat on purpose (`product_name`,
`manufacturer`, `category`, `mount`, `sensor`, `resolution`, `weight`, `power`,
`interfaces`, `key_specs`). The model is told to return **only** JSON and to use
`null` when a value isn't in the text - no guessing, no outside knowledge. The
reply parser tolerates code fences and stray prose and drops unknown keys, so a
malformed answer degrades to a partial record instead of crashing the run.

## Usage

```bash
pip install -r requirements.txt
export ANTHROPIC_API_KEY=sk-...

# enrich a manual into the catalog
python -m catalog_enrich.cli enrich camera_manual.pdf --db catalog.db --print

# semantic search over everything you've ingested
python -m catalog_enrich.cli search "PL mount camera with SDI out" --db catalog.db
```

Scanned PDFs need Tesseract on the system (`apt-get install tesseract-ocr`).
Pass `--no-ocr` to skip the OCR fallback for clean, text-layer PDFs.

## Tests

```bash
pytest -q
```

The suite runs offline - it injects a fake LLM caller and uses an in-process
vector index, so no API key or Tesseract install is needed in CI.

## Notes

The vector search here is a small bag-of-words cosine index, enough to prove
ranking in a proof-of-concept and to test offline. For production recall, swap
`store._embed` for a real embedding API and back it with Chroma or pgvector.
