from fastapi import FastAPI, UploadFile, File
from groq import Groq
import fitz  
import base64
import json
import re
import os
from datetime import datetime
from dotenv import load_dotenv
from pathlib import Path

load_dotenv()
app = FastAPI()
client = Groq(api_key=os.getenv("GROQ_API_KEY", "your_key_here"))

# Create files directory if it doesn't exist
FILES_DIR = Path("files")
FILES_DIR.mkdir(exist_ok=True)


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
    
    return {
        "data": extracted_data,
        "saved_file": str(filepath)
    }


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)