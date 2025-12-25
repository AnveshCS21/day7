# llm_utils.py
# This file hides all LLM API logic

import os
import requests
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Read Hugging Face token securely
HF_API_TOKEN = os.getenv("HF_API_TOKEN")

# Model name
MODEL_NAME = "facebook/bart-large-cnn"

# Hugging Face router endpoint
API_URL = f"https://router.huggingface.co/hf-inference/models/{MODEL_NAME}"

# Request headers
HEADERS = {
    "Authorization": f"Bearer {HF_API_TOKEN}",
    "Content-Type": "application/json"
}

def generate_summary(text: str) -> dict:
    """
    Reusable function to generate summary from text.
    Hides API details from main application.
    """

    # Prepare prompt
    payload = {
        "inputs": f"Summarize the following text:\n{text}"
    }

    # Call Hugging Face API
    response = requests.post(
        API_URL,
        headers=HEADERS,
        json=payload,
        timeout=30
    )

    # Handle API failure
    if response.status_code != 200:
        raise Exception(f"LLM Error: {response.text}")

    data = response.json()

    # Extract summary safely
    summary = data[0].get("summary_text", "")

    # Free HF inference usually does not return token usage
    token_usage = data[0].get("usage", None)

    # Clean return object
    return {
        "summary": summary,
        "token_usage": token_usage
    }
