"""Nexora harness:
Run it with:  uv run main.py   → http://localhost:8000 (docs at /docs)
"""

import boto3
import uvicorn
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import json

app = FastAPI(title="Nexora Harness")
region_name_const = "ap-southeast-1"
nova_lite_model_id = "global.amazon.nova-2-lite-v1:0"

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000", "http://127.0.0.1:3000"],
    allow_methods=["*"],
    allow_headers=["*"],
)


class ChatRequest(BaseModel):
    message: str


class ChatResponse(BaseModel):
    reply: str


client = boto3.client("bedrock-runtime", region_name=region_name_const)


def sendReq2LLM(input: str, model_id: str):
    response = client.converse(
        modelId=model_id,
        messages=[{"role": "user", "content": [{"text": input}]}],
    )
    # print(json.dumps(response, indent=4))
    # print(response["output"]["message"]["content"][0]["text"])
    return response["output"]["message"]["content"][0]["text"]


@app.post("/api/chat")
def chat(request: ChatRequest) -> ChatResponse:
    response = sendReq2LLM(request.message, nova_lite_model_id)
    return ChatResponse(reply=f"{response}")


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)
