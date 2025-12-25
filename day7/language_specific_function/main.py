from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from llm_utils import generate_summary

app = FastAPI(title="Summarization API")

class TextRequest(BaseModel):
    text: str

@app.post("/summarize")
def summarize(data: TextRequest):
    try:
        # Call reusable utility
        return generate_summary(data.text)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/")
def health():
    return {"status": "API running"}
