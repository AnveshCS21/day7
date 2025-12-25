from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import requests
import os
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Hugging Face Token
HF_API_TOKEN = os.getenv("HF_API_TOKEN")
if not HF_API_TOKEN:
    raise RuntimeError("HF_API_TOKEN not set in .env file")

# ✅ Use INSTRUCTION-TUNED MODEL (IMPORTANT)
HF_API_URL = "https://router.huggingface.co/models/mistralai/Mistral-7B-Instruct-v0.2"

HEADERS = {
    "Authorization": f"Bearer {HF_API_TOKEN}",
    "Content-Type": "application/json"
}

app = FastAPI(
    title="AI Explain API",
    description="Explains backend code and API specs using LLM",
    version="1.0"
)

# ---------- Request Schema ----------
class ExplainRequest(BaseModel):
    code: str
    spec: str

# ---------- Health Check ----------
@app.get("/")
def health():
    return {"status": "API is running"}

# ---------- AI Explain Endpoint ----------
@app.post("/ai/explain")
def explain(data: ExplainRequest):
    prompt = f"""
You are a senior backend engineer and technical writer.

Explain the following clearly in simple language.

Return sections:
- Purpose
- Inputs
- Output
- Logic Explanation
- Edge Cases
- Documentation Summary

Code:
{data.code}

Specification:
{data.spec}
"""

    payload = {
        "inputs": prompt,
        "parameters": {
            "max_new_tokens": 400,
            "temperature": 0.3
        }
    }

    try:
        response = requests.post(
            HF_API_URL,
            headers=HEADERS,
            json=payload,
            timeout=60
        )
    except requests.exceptions.RequestException as e:
        raise HTTPException(status_code=500, detail=str(e))

    # ❗ Important: Print error if HF fails
    if response.status_code != 200:
        print("HF STATUS:", response.status_code)
        print("HF RESPONSE:", response.text)
        raise HTTPException(
            status_code=500,
            detail="Hugging Face LLM error"
        )

    result = response.json()

    return {
        "explanation": result[0]["generated_text"]
    }
