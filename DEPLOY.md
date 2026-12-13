# Local container preparation

Required environment variable names for this deployment:

- GEMINI_API_KEY
- JWT_SECRET_KEY
- ALLOWED_ORIGINS
- AGROSPHERE_DB_URL

Configure these in the host environment before running Docker. Keep credentials
outside the image. ALLOWED_ORIGINS accepts comma-separated explicit browser origins;
wildcards are rejected. Point the SQLite database at a file under the persistent
data mount. The application has a development CORS default when the variable is absent.

The image includes the TNAU PDF from `backend/data/pdfs`. Before publishing an image
or keeping that PDF in a public repository, the owner must confirm that TNAU permits
redistribution.

Container memory requirement: **not measured**.

From the repository root, build the image and create empty runtime volumes:

```sh
docker build -f backend/Dockerfile -t agrosphere-api .
docker volume create agrosphere-data
docker volume create agrosphere-vectors
```

The build command above has **NOT** been run or measured.

## Persistence

`AGROSPHERE_DB_URL` sets the database path. It defaults to `backend/agrosphere.db`
inside the container. Without a mounted volume for that path or a Postgres database,
all users and their records are lost when the container is replaced or redeployed.
Use the existing `/app/backend/data` named volume layout and set
`AGROSPHERE_DB_URL=sqlite:////app/backend/data/agrosphere.db`; this keeps the database
under the mounted volume and avoids a separate `/data` mount. A newly created empty
named volume at `/app/backend/data` is initialized from the image contents, including
`data/pdfs`; an existing volume keeps its contents. Do not bind mount another PDF
directory over `data/pdfs` unless intentionally replacing the bundled corpus.

The vector index in `.chroma` and `data/bm25_index.pkl` is rebuilt at first start
when either is missing. Keep the `/app/backend/.chroma` and `/app/backend/data`
volumes to persist the generated indexes across redeploys.

Run locally with the bundled corpus and persistent named volumes:

```sh
docker run --name agrosphere-local -p 127.0.0.1:8000:8000 \
  --env GEMINI_API_KEY --env JWT_SECRET_KEY \
  --env ALLOWED_ORIGINS \
  -e AGROSPHERE_DB_URL=sqlite:////app/backend/data/agrosphere.db \
  --mount type=volume,src=agrosphere-data,dst=/app/backend/data \
  --mount type=volume,src=agrosphere-vectors,dst=/app/backend/.chroma \
  agrosphere-api
```

The entrypoint runs `ingest_pdfs.py` only if the Chroma directory or BM25 file is
missing. Ingestion may download the embedding model on first use. A missing or
empty PDF corpus makes initial ingestion fail instead of starting an empty server.
Existing indexes are reused; updating the corpus requires a separate deliberate
re-ingestion, not an automatic rebuild on every startup.

After ingestion, Uvicorn listens on all container interfaces using `$PORT`, defaulting to `8000`.
`GET /api/ready` returns 503 while the nonempty vector store and reranker are
loading, then 200 after both load. Warmup may download the reranker on first use.
A warmup failure leaves readiness at 503; resolve the cause and restart the container.
`GET /api/health` retains its existing behavior and is not a readiness signal.

Embedding and reranker models download on first start into the container user's cache,
which is not persisted by the current volume mounts. The first start can be slow; the
health check allows a 180-second start period. A cache volume or baked-in models can
avoid repeated downloads on later container starts.

```sh
curl -i http://localhost:8000/api/ready
```

Only `backend/requirements.txt` is installed in the image. Explicit training and
ML-test pins are in `backend/requirements-ml.txt`, with their versions unchanged.
The runtime still uses sentence-transformers for reranking, which requires PyTorch
transitively; this split does **not** produce a Torch-free runtime. The image does
not include the repository's local ONNX classifier artifacts.

No image build, runtime memory measurement, model download, or deployment was
performed while preparing these files.
