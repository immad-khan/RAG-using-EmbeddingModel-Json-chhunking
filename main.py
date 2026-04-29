from fastapi import FastAPI, UploadFile, File
from pydantic import BaseModel
from groq import Groq
import fitz  
import json
import re
import os
from datetime import datetime
from dotenv import load_dotenv
from pathlib import Path

# Optional imports for RAG - graceful fallback if not installed
try:
    import chromadb
    from sentence_transformers import SentenceTransformer
    RAG_ENABLED = True
except ImportError:
    RAG_ENABLED = False

load_dotenv()
app = FastAPI()
client = Groq(api_key=os.getenv("GROQ_API_KEY", "your_key_here"))

# Initialize Chroma DB and embedding model only if available
chroma_client = None
embedding_model = None
collection = None

if RAG_ENABLED:
    chroma_client = chromadb.Client()
    embedding_model = SentenceTransformer('all-MiniLM-L6-v2')
    collection = chroma_client.get_or_create_collection(
        name="pdf_documents",
        metadata={"hnsw:space": "cosine"}
    )

# Create files directory if it doesn't exist
FILES_DIR = Path("files")
FILES_DIR.mkdir(exist_ok=True)


class ChatQuery(BaseModel):
    query: str
    top_k: int = 3


def extract_pdf_text_pymupdf(content: bytes) -> str:
    """Extract text from PDF bytes using PyMuPDF (fitz)."""
    doc = fitz.open(stream=content, filetype="pdf")  # ✅ reads from bytes, no cursor issue
    return "".join([page.get_text() for page in doc])


def clean_json(raw: str) -> dict:
    """Strip markdown fences and parse JSON safely."""
    cleaned = re.sub(r"```(?:json)?|```", "", raw).strip()
    start = cleaned.find("{")
    end = cleaned.rfind("}") + 1
    if start != -1 and end != 0:
        cleaned = cleaned[start:end]
    return json.loads(cleaned)


@app.post("/parse")
async def parse_document(file: UploadFile = File(...)):
    content = await file.read()  # ✅ read once into bytes

    # Only accept PDF files
    if file.content_type != "application/pdf":
        return {"error": "Only PDF files are supported"}

    # Extract text from PDF
    text = extract_pdf_text_pymupdf(content)
    prompt = f"Extract all relevant information from this document into a structured JSON object. Return only valid JSON:\n\n{text}"
    model = "llama-3.3-70b-versatile"
    messages = [{"role": "user", "content": prompt}]

    response = client.chat.completions.create(
        model=model,
        messages=messages,
        response_format={"type": "json_object"},
    )

    raw = response.choices[0].message.content
    extracted_data = clean_json(raw)
    
    # Save JSON to file with timestamp
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = f"parsed_{timestamp}.json"
    filepath = FILES_DIR / filename
    
    with open(filepath, "w", encoding="utf-8") as f:
        json.dump(extracted_data, f, indent=2, ensure_ascii=False)
    
    # Store in Chroma DB for RAG
    doc_id = f"doc_{timestamp}"
    doc_text = json.dumps(extracted_data, ensure_ascii=False)
    
    vectors_stored = 0
    
    # Store in Chroma DB for RAG if available
    if RAG_ENABLED:
        try:
            chunks = split_into_chunks(doc_text, chunk_size=500)
            for idx, chunk in enumerate(chunks):
                chunk_id = f"{doc_id}_chunk_{idx}"
                embedding = embedding_model.encode(chunk).tolist()
                collection.add(
                    ids=[chunk_id],
                    embeddings=[embedding],
                    documents=[chunk],
                    metadatas=[{"source": filename, "chunk_index": idx}]
                )
            vectors_stored = len(chunks)
        except Exception as e:
            print(f"Warning: Failed to store vectors in Chroma: {e}")
    
    return {
        "data": extracted_data,
        "saved_file": str(filepath),
        "vectors_stored": vectors_stored,
        "rag_enabled": RAG_ENABLED
    }


def split_into_chunks(text: str, chunk_size: int = 500) -> list:
    """Split text into overlapping chunks."""
    chunks = []
    for i in range(0, len(text), chunk_size - 100):  # 100 char overlap
        chunks.append(text[i:i + chunk_size])
    return chunks


@app.post("/chat")
async def chat_with_rag(chat_query: ChatQuery):
    """Chat endpoint with RAG - retrieves relevant context from stored documents."""
    if not RAG_ENABLED:
        return {
            "query": chat_query.query,
            "response": "RAG is not available. Please install chromadb and sentence-transformers.",
            "context_used": 0,
            "error": "RAG dependencies not installed"
        }
    
    query = chat_query.query
    top_k = chat_query.top_k
    
    try:
        # Embed the query
        query_embedding = embedding_model.encode(query).tolist()
        
        # Retrieve relevant documents from Chroma
        results = collection.query(
            query_embeddings=[query_embedding],
            n_results=top_k
        )
        
        # Prepare context from retrieved documents
        context = ""
        if results["documents"] and len(results["documents"]) > 0:
            for doc in results["documents"][0]:
                context += doc + "\n"
        
        # Generate response with RAG
        system_prompt = """You are a helpful assistant that answers questions based on provided document context. 
        Use the provided context to answer the user's question accurately. 
        If the context doesn't contain relevant information, say so clearly."""
        
        rag_prompt = f"""Context from documents:
        {context}
        
        User question: {query}"""
        
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": rag_prompt}
        ]
        
        response = client.chat.completions.create(
            model="llama-3.3-70b-versatile",
            messages=messages,
            temperature=0.7,
            max_tokens=1024
        )
        
        return {
            "query": query,
            "response": response.choices[0].message.content,
            "context_used": len(results["documents"][0]) if results["documents"] else 0
        }
    except Exception as e:
        return {
            "query": query,
            "response": f"Error processing query: {str(e)}",
            "context_used": 0,
            "error": str(e)
        }


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)