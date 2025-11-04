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

@app.post("/query")
async def query(payload: dict = Body(...)):
    ...
