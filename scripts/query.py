from fastapi import FastAPI, UploadFile, Form, Body
import os, tempfile
from supabase import create_client
from openai import OpenAI
from dotenv import load_dotenv
from pypdf import PdfReader
from docx import Document

# --- Load environment ---
load_dotenv()
app = FastAPI(title="Asfar Visuals RAG API", version="0.1.0")

# --- Environment variables ---
SUPABASE_URL = os.getenv("SUPABASE_URL")
SUPABASE_ANON_KEY = os.getenv("SUPABASE_ANON_KEY")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")

supabase = create_client(SUPABASE_URL, SUPABASE_ANON_KEY)
client = OpenAI(api_key=OPENAI_API_KEY)


# ==========================================================
# 📥 Ingest Endpoint
# ==========================================================
@app.post("/ingest")
async def ingest(client_id: str = Form(...), file: UploadFile = None):
    """Uploads a document, extracts text, creates embeddings, and stores it in Supabase."""
    with tempfile.NamedTemporaryFile(delete=False) as tmp:
        tmp.write(await file.read())
        tmp_path = tmp.name

    text = ""
    if file.filename.endswith(".pdf"):
        reader = PdfReader(tmp_path)
        for page in reader.pages:
            text += page.extract_text() + "\n"
    elif file.filename.endswith(".docx"):
        doc = Document(tmp_path)
        for p in doc.paragraphs:
            text += p.text + "\n"
    else:
        text = open(tmp_path).read()

    embedding = client.embeddings.create(
        model="text-embedding-3-small",
        input=text
    ).data[0].embedding

    supabase.table("documents").insert({
        "client_id": client_id,
        "filename": file.filename,
        "text": text
    }).execute()

    return {"status": "ok", "filename": file.filename}


# ==========================================================
# 💬 Query Endpoint
# ==========================================================
@app.post("/query")
async def query(payload: dict = Body(...)):
    """Retrieves matching text chunks and generates an AI answer without needing client_id."""
    question = payload.get("question", "").strip()
    if not question:
        return {"error": "Missing question field in JSON body."}

    print("Creating query embedding...")
    embedding = client.embeddings.create(
        model="text-embedding-3-small",
        input=question
    ).data[0].embedding

    print("Finding best client match...")
    response = supabase.rpc(
        "match_chunks_global",
        {
            "p_match_count": 3,
            "p_query_embedding": embedding
        }
    ).execute()

    if not response.data:
        return {"answer": "No documents found in Supabase."}

    top_client_id = response.data[0]["client_id"]
    print(f"Best matching client: {top_client_id}")

    context = "\n\n".join([match["content"] for match in response.data])

    prompt = f"""
    You are a retrieval-based assistant.
    Answer ONLY with information that appears in the context below.
    If the context does not contain enough information to answer,
    reply exactly with: "Not found in the provided documents."

    Context:
    {context}

    Question: {question}
    """

    answer = client.responses.create(model="gpt-5", input=prompt)

    return {
        "client_detected": top_client_id,
        "question": question,
        "answer": answer.output_text.strip(),
        "context_used": context[:500]
    }
