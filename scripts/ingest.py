import os
import argparse
from dotenv import load_dotenv
from supabase import create_client
from openai import OpenAI
from pypdf import PdfReader
import tiktoken
import docx

# Load environment variables from parent directory
env_path = os.path.join(os.path.dirname(__file__), '..', '.env')
load_dotenv(dotenv_path=env_path)

# Read variables
SUPABASE_URL = os.getenv("SUPABASE_URL")
SUPABASE_ANON_KEY = os.getenv("SUPABASE_ANON_KEY")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
EMBED_MODEL = os.getenv("OPENAI_EMBED_MODEL", "text-embedding-3-small")
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "900"))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "120"))

# Guard clause
if not (SUPABASE_URL and SUPABASE_ANON_KEY and OPENAI_API_KEY):
    raise RuntimeError("Missing SUPABASE_URL / SUPABASE_ANON_KEY / OPENAI_API_KEY")

sb = create_client(SUPABASE_URL, SUPABASE_ANON_KEY)
client = OpenAI(api_key=OPENAI_API_KEY)
enc = tiktoken.get_encoding("cl100k_base")

def num_tokens(text: str) -> int:
    return len(enc.encode(text))

def chunk_text(text: str, size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP):
    tokens = enc.encode(text)
    chunks = []
    start = 0
    while start < len(tokens):
        end = start + size
        chunk_tokens = tokens[start:end]
        chunk_text = enc.decode(chunk_tokens)
        chunks.append(chunk_text)
        start = end - overlap
        if start < 0:
            start = 0
        if end >= len(tokens):
            break
    return chunks

def extract_text(path: str) -> str:
    lower = path.lower()
    if lower.endswith(".pdf"):
        with open(path, "rb") as f:
            reader = PdfReader(f)
            return "\n".join([p.extract_text() or "" for p in reader.pages])
    elif lower.endswith(".docx"):
        d = docx.Document(path)
        return "\n".join([p.text for p in d.paragraphs])
    else:
        with open(path, "r", encoding="utf-8", errors="ignore") as f:
            return f.read()

def embed_texts(texts):
    res = client.embeddings.create(model=EMBED_MODEL, input=texts)
    return [d.embedding for d in res.data]

def ingest_file(client_id: str, path: str):
    text = extract_text(path).strip()
    if not text:
        print(f"[skip] empty text: {path}")
        return

    # Insert doc
    doc = {
        "client_id": client_id,
        "filename": os.path.basename(path),
        "mime": None,
        "text": text,
        "tokens": num_tokens(text),
    }
    ins = sb.table("documents").insert(doc).execute()
    doc_id = ins.data[0]["id"]

    chunks = chunk_text(text)
    embs = embed_texts(chunks)

    rows = []
    for i, (c, e) in enumerate(zip(chunks, embs)):
        rows.append({
            "doc_id": doc_id,
            "client_id": client_id,
            "chunk_index": i,
            "content": c,
            "tokens": num_tokens(c),
            "embedding": e
        })

    BATCH = 100
    for i in range(0, len(rows), BATCH):
        sb.table("doc_chunks").insert(rows[i:i+BATCH]).execute()

    print(f"[ok] {path} → {len(rows)} chunks")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--client-id", required=True, help="tenant/client identifier")
    parser.add_argument("--docs-dir", default="docs", help="directory of documents")
    args = parser.parse_args()

    os.makedirs(args.docs_dir, exist_ok=True)
    files = [os.path.join(args.docs_dir, f) for f in os.listdir(args.docs_dir)
             if f.lower().endswith((".pdf", ".txt", ".docx"))]

    if not files:
        print(f"No files in {args.docs_dir}. Place PDFs/TXT/DOCX and rerun.")
        raise SystemExit(1)

    for p in files:
        ingest_file(args.client_id, p)
