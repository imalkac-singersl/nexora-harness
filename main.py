"""Nexora harness:
Run it with:  uv run main.py   → http://localhost:8000 (docs at /docs)
"""

import boto3
import uvicorn
from botocore.exceptions import ClientError
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

app = FastAPI(title="Nexora Harness")
region_name_const = "ap-southeast-1"

ALLOWED_MODEL_IDS = {
    "global.amazon.nova-2-lite-v1:0",
    "global.anthropic.claude-haiku-4-5-20251001-v1:0",
    "global.openai.gpt-5.6-luna",
}

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000", "http://127.0.0.1:3000"],
    allow_methods=["*"],
    allow_headers=["*"],
)


class ChatRequest(BaseModel):
    message: str
    model_id: str | None = None


class ChatResponse(BaseModel):
    reply: str


client = boto3.client("bedrock-runtime", region_name=region_name_const)


def sendReq2LLM(input: str, model_id: str) -> str:
    response = client.converse(
        modelId=model_id,
        messages=[{"role": "user", "content": [{"text": input}]}],
    )
    blocks = response["output"]["message"]["content"]
    # Reasoning models may lead with a reasoningContent block, so keep only text blocks.
    return "".join(b["text"] for b in blocks if "text" in b)


@app.post("/api/chat")
def chat(request: ChatRequest) -> ChatResponse:
    model_id = request.model_id

    if model_id not in ALLOWED_MODEL_IDS:
        raise HTTPException(status_code=400, detail=f"Unsupported model_id: {model_id}")
    try:
        reply = sendReq2LLM(request.message, model_id)
    except ClientError as e:  # e.g. AccessDenied if the model isn't enabled
        raise HTTPException(status_code=502, detail=e.response["Error"]["Message"])
    return ChatResponse(reply=reply)


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)
