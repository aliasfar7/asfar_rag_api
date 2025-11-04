# Asfar Visuals — RAG Knowledge Assistant (Starter Kit)

This is a minimal, production-ready **POC** to answer questions from uploaded documents with citations.
Stack: **FastAPI** (Python) + **Supabase (Postgres + pgvector)** + **OpenAI**.

---

## 1) What you get
- `supabase_schema.sql` — tables + indexes + similarity function
- `app/main.py` — FastAPI with `/ingest` and `/ask` endpoints
- `scripts/ingest.py` — local bulk-ingestion for files in `./docs`
- `requirements.txt` — dependencies
- `.env.example` — environment variables to set
- `docs/` — put PDFs/TXT/DOCX here for bulk ingest

---

## 2) Quick start

### A) Create Supabase project
1. In Supabase, **enable pgvector** (Database → Extensions → `vector`).
2. Run `supabase_schema.sql` in SQL editor.

### B) Set environment variables
Copy `.env.example` to `.env` and fill:
- `OPENAI_API_KEY` — from OpenAI
- `SUPABASE_URL`, `SUPABASE_ANON_KEY` — from your Supabase project
- (Optional) tweak models / chunk sizes

### C) Install & run API
```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
```

### D) Ingest some docs
Put files in `./docs`, then:
```bash
python scripts/ingest.py --client-id demo-client
```

### E) Ask questions
```bash
curl -X POST http://localhost:8000/ask   -H "Content-Type: application/json"   -d '{"client_id":"demo-client","question":"What is our vacation policy?"}'
```

You’ll get JSON with `answer` and `citations` (filename + chunk index).

---

## 3) Lovable wiring (no-code UI)
- Build a simple chat page in Lovable.
- On **file upload**, call `POST /ingest` with `client_id` & file.
- On **message send**, call `POST /ask` with `{ client_id, question }`.
- Render `answer` and show `citations` beneath.

---

## 4) Notes
- Default embedding model: `text-embedding-3-small` (1536 dims).
- Retrieval returns top 6 chunks (tunable).
- Keep per-request context ≤ 6–7K tokens to control cost.
- Add auth (e.g., a shared secret header) before client access in production.
