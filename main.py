from fastapi import FastAPI, UploadFile, File, Form
from groq import Groq
import fitz  
import base64
import json
import re
import os
from dotenv import load_dotenv

load_dotenv()
app = FastAPI()
client = Groq(api_key=os.getenv("GROQ_API_KEY", "your_key_here"))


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
async def parse_document(file: UploadFile = File(...), doc_type: str = Form(...)):
    content = await file.read()  # ✅ read once into bytes

    if file.content_type == "application/pdf":
        text = extract_pdf_text_pymupdf(content)  # ✅ pass bytes directly
        prompt = f"Extract {doc_type} details from this text into a JSON object: {text}"
        model = "llama-3.3-70b-versatile"
        messages = [{"role": "user", "content": prompt}]

        response = client.chat.completions.create(
            model=model,
            messages=messages,
            response_format={"type": "json_object"},  # ✅ safe for text models only
        )
    else:
        base64_image = base64.b64encode(content).decode("utf-8")
        mime = file.content_type or "image/jpeg"
        prompt = f"Parse this {doc_type} image into a structured JSON format. Return only valid JSON."
        model = "llama-3.2-90b-vision-preview"
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{base64_image}"}},
                ],
            }
        ]

        response = client.chat.completions.create(
            model=model,
            messages=messages,
            # ✅ NO response_format here — vision models don't support it on Groq
        )

    raw = response.choices[0].message.content
    return clean_json(raw)  # ✅ handles markdown-wrapped JSON from vision model


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)