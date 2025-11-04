import os
import io
from typing import List, Dict, Any
from fastapi import FastAPI, UploadFile, File, Form
from fastapi import Body
from pydantic import BaseModel
from dotenv import load_dotenv
from supabase import create_client, Client
from openai import OpenAI
import tiktoken
from pypdf import PdfReader
import docx

load_dotenv()

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
CHAT_MODEL = os.getenv("OPENAI_CHAT_MODEL", "gpt-4o-mini")
EMBED_MODEL = os.getenv("OPENAI_EMBED_MODEL", "text-embedding-3-small")
SUPABASE_URL = os.getenv("SUPABASE_URL")
SUPABASE_ANON_KEY = os.getenv("SUPABASE_ANON_KEY")

CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "900"))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "120"))
TOP_K = int(os.getenv("TOP_K", "6"))
MAX_CONTEXT_TOKENS = int(os.getenv("MAX_CONTEXT_TOKENS", "6500"))

if not (OPENAI_API_KEY and SUPABASE_URL and SUPABASE_ANON_KEY):
    raise RuntimeError("Missing required environment variables. Check .env")

# Clients
client = OpenAI(api_key=OPENAI_API_KEY)
sb: Client = create_client(SUPABASE_URL, SUPABASE_ANON_KEY)

app = FastAPI(title="Asfar Visuals — RAG Assistant API")


def num_tokens(text: str, model: str = "cl100k_base") -> int:
    enc = tiktoken.get_encoding(model)
    return len(enc.encode(text))


def extract_text_from_upload(file: UploadFile) -> str:
    name = file.filename.lower()
    data = file.file.read()
    if name.endswith(".pdf"):
        buf = io.BytesIO(data)
        reader = PdfReader(buf)
        pages = [p.extract_text() or "" for p in reader.pages]
        return "\n".join(pages)
    elif name.endswith(".docx"):
        buf = io.BytesIO(data)
        d = docx.Document(buf)
        return "\n".join([p.text for p in d.paragraphs])
    else:
        # treat as utf-8 text
        return data.decode("utf-8", errors="ignore")


def chunk_text(text: str, size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP):
    tokens = tiktoken.get_encoding("cl100k_base").encode(text)
    chunks = []
    start = 0
    while start < len(tokens):
        end = start + size
        chunk_tokens = tokens[start:end]
        chunk_text = tiktoken.get_encoding("cl100k_base").decode(chunk_tokens)
        chunks.append(chunk_text)
        start = end - overlap
        if start < 0:
            start = 0
        if end >= len(tokens):
            break
    return chunks


def embed_texts(texts: List[str]) -> List[List[float]]:
    res = client.embeddings.create(model=EMBED_MODEL, input=texts)
    return [d.embedding for d in res.data]


class AskRequest(BaseModel):
    client_id: str
    question: str


@app.post("/ingest")
async def ingest(client_id: str = Form(...), file: UploadFile = File(...)):
    """Upload a single file, parse, chunk, embed, and store in Supabase."""
    raw_text = extract_text_from_upload(file).strip()
    if not raw_text:
        return {"status": "error", "message": "No text extracted"}

    # Insert document row
    doc = {
        "client_id": client_id,
        "filename": file.filename,
        "mime": file.content_type,
        "text": raw_text,
        "tokens": num_tokens(raw_text),
    }
    doc_ins = sb.table("documents").insert(doc).execute()
    doc_id = doc_ins.data[0]["id"]

    chunks = chunk_text(raw_text, CHUNK_SIZE, CHUNK_OVERLAP)
    embeddings = embed_texts(chunks)

    rows = []
    for i, (content, emb) in enumerate(zip(chunks, embeddings)):
        rows.append({
            "doc_id": doc_id,
            "client_id": client_id,
            "chunk_index": i,
            "content": content,
            "tokens": num_tokens(content),
            "embedding": emb,
        })

    # Bulk insert chunks in batches to avoid payload limits
    BATCH = 100
    for i in range(0, len(rows), BATCH):
        sb.table("doc_chunks").insert(rows[i:i+BATCH]).execute()

    return {"status": "ok", "doc_id": doc_id, "chunks": len(rows)}


@app.post("/ask")
async def ask(payload: AskRequest):
    """Retrieve top chunks and answer with citations."""
    # Embed the question
    q_emb = client.embeddings.create(model=EMBED_MODEL, input=payload.question).data[0].embedding

    # Call Postgres function for similarity search
    # Note: supabase-py sends vectors as JSON arrays automatically
    rpc = sb.rpc("match_chunks", {
        "p_client_id": payload.client_id,
        "p_query_embedding": q_emb,
        "p_match_count": TOP_K
    }).execute()

    matches = rpc.data or []

    # Build context & citations (clip to MAX_CONTEXT_TOKENS)
    context_parts = []
    citations = []
    used_tokens = 0
    for m in matches:
        ctext = m["content"]
        ctoks = num_tokens(ctext)
        if used_tokens + ctoks > MAX_CONTEXT_TOKENS:
            break
        context_parts.append(ctext)
        used_tokens += ctoks
        citations.append({
            "chunk_id": m["id"],
            "doc_id": m["doc_id"],
            "similarity": round(m["similarity"], 4)
        })

    context_block = "\n\n---\n".join(context_parts) if context_parts else "NO_CONTEXT"

    system_prompt = (
        "You are an internal assistant for this company's documents. "
        "Answer ONLY using the provided <context>. If the answer is not in context, say: "
        "'I don’t have that information in the current documents.' Keep answers concise."
    )

    user_msg = f"<context>\n{context_block}\n</context>\n\nQuestion: {payload.question}"

    chat = client.chat.completions.create(
        model=CHAT_MODEL,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_msg},
        ],
        temperature=0.2
    )

    answer = chat.choices[0].message.content

    return {
        "answer": answer,
        "citations": citations,
        "chunks_used": len(context_parts),
        "tokens_context": used_tokens
    }
