#!/bin/sh
set -eu

cd "$(dirname "$0")"
if [ ! -d .chroma ] || [ ! -f data/bm25_index.pkl ]; then
    python ingest_pdfs.py
fi

exec python -m uvicorn main:app --host 0.0.0.0 --port "${PORT:-8000}"
