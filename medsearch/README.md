# MedSearch
Lightweight Django 5 search demo for Vietnamese medication content. The app ships with a pure-Python TF-IDF engine, a Bootstrap UI, and a small evaluation harness so you can iterate on ranking quality without extra infrastructure.

## Features
- **TF-IDF based** full-text search built in `search/utils.py`, highlighting hits inside snippets.
- **Underthesea-powered** Vietnamese tokenization for high accuracy.
- **Inverted Index loading:** Pre-built index from Module 2 is supported to speed up startup.
- Web UI at `/` with quick links to the auto-evaluation dashboard and API.
- JSON API at `/api/search/?q=` returning the top 50 results with scores and metadata.
- Evaluation view at `/evaluate-auto/` that runs canned healthcare queries and reports MAP, P@10, nDCG@10, and RR.
- Pluggable corpus loader that can ingest JSON datasets and can be swapped via an env var or Django setting.

## Requirements
- Python 3.11+ (matches Django 5.2’s supported versions)
- pip / virtualenv tooling
- `underthesea` library for Vietnamese tokenization
- Sample dataset under `data/medicines.json` and `data/inverted_index.json`

## Quick start
```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python manage.py migrate             # creates the local sqlite DB
python manage.py runserver 0.0.0.0:8000
```
Visit http://localhost:8000 to use the UI, and http://localhost:8000/evaluate-auto/ for the ranking metrics.

## Configuring the corpus
The search index is built the first time `search/utils.py` is imported. A data file is picked using the following priority:

1. `settings.MEDSEARCH_CORPUS_PATH`
2. `MEDSEARCH_CORPUS_PATH` environment variable
3. `data/medicines.json` (default path in this repo)
4. `data/thuoc.jsonl`
5. `data/thuoc.json`

The system also loads the pre-built index from:
1. `settings.MEDSEARCH_INDEX_PATH`
2. `data/inverted_index.json`

If none of the files exist, a tiny in-memory sample is used so the UI remains functional.

### Supported formats
- **JSONL / NDJSON:** one record per line
- **JSON array:** `[ {}, {}, ... ]`
- **JSON object:** either `{ "data": [ ... ] }` or a single dict describing one medicine

Each record is normalized via `_ensure_record_shape`, so the following keys are recognized (others are preserved as-is):

| Field | Description |
| --- | --- |
| `doc_id` | Stable identifier (auto-generated when missing) |
| `ten_thuoc` | Medicine name (used for display) |
| `cong_dung` | Main description / usage text used in snippets |
| `duong_dung`, `nha_sx`, `gia_tien`, `xuat_xu`, `dang_bao_che`, `lieu_dung_va_cach_dung` | Optional metadata included in the index |
| `nguon_url` / `url` | Source link shown in the UI |

After replacing the corpus file, either restart the dev server or reload the index from a shell:

```bash
python manage.py shell -c "from search.utils import reload_index; reload_index()"
```

## Using the application
- **Web search:** submit queries from `/`. The page shows the number of matches, snippet with highlighted tokens, and a source link when available.
- **REST API:** `GET /api/search/?q=<query>` returns JSON:
  ```json
  {
    "query": "paracetamol 500mg",
    "results": [
      {
        "doc_id": "thuoc_3698",
        "score": 7.21,
        "ten_thuoc": "Paracetamol 500mg ST",
        "cong_dung": "Giảm đau hạ sốt...",
        "url": "https://..."
      }
    ]
  }
  ```
- **Auto evaluation:** `/evaluate-auto/` runs a built-in set of Vietnamese health queries (see `AUTO_QUERIES` in `search/views.py`) and estimates relevant IDs by token overlap. Use this view to gauge the effect of corpus or BM25 parameter changes.

## Offline evaluation assets
The `evaluate/` folder holds manual assets you can curate:

- `evaluate/queries.json` – curated evaluation queries.
- `evaluate/ground_truth.json` – mapping from query label ➜ list of `doc_id`s considered relevant.
- `evaluate/results.json` – placeholder for exporting evaluation outputs if you add tooling.

You can point additional scripts to these files or adapt them for a more rigorous ground-truth process.

## Project layout
```
medsearch/
├── manage.py
├── medsearch/          # Django project config
├── search/             # App: views, BM25 utils, templates
├── data/               # Default corpus + helper artifacts
├── evaluate/           # Evaluation queries / labels
├── static/             # Front-end assets (Bootstrap-driven UI)
└── requirements.txt
```

## Troubleshooting
- **No results returned:** confirm `MEDSEARCH_CORPUS_PATH` points to a readable file and that records contain either `ten_thuoc` or `cong_dung`.
- **Unicode issues:** the tokenizer strips Vietnamese diacritics internally, so keep the source text UTF-8 encoded.
- **Stale index after data edits:** call `reload_index()` or restart the server to rebuild the BM25 postings.

## Next steps
- Customize the ground-truth JSON and hook up a more precise evaluator if you have labeled data.
- Tune `TFIDFIndex` in `search/utils.py` to match your corpus characteristics.
- Add authentication or rate limiting before exposing the JSON API publicly.

## Contributer
- SEG301_GR2_FA25