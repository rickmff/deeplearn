import importlib

import uvicorn
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

# File names that start with a number cannot use the normal "import" statement
use_llm = importlib.import_module("09_use_llm")

# Load the model once, when the server starts
model, tokenizer = use_llm.load_model()

app = FastAPI(title="Simple LLM")

# The limits stop one request from keeping the server busy for too long
class GenerateRequest(BaseModel):
    prompt: str = Field(min_length=1, max_length=1000, examples=["Capitu"])
    max_new_tokens: int = Field(default=200, ge=1, le=500)
    temperature: float = Field(default=0.8, ge=0.1, le=2)
    top_k: int = Field(default=40, ge=1, le=200)
    seed: int | None = Field(default=None, ge=0, lt=2**63)

class GenerateResponse(BaseModel):
    text: str

@app.get("/health")
def health():
    return {"status": "ok"}

# A normal "def" runs in a separate thread, so the server still answers other requests
@app.post("/generate")
def generate(request: GenerateRequest) -> GenerateResponse:
    try:
        text = use_llm.generate(model, tokenizer, request.prompt, request.max_new_tokens,
                                request.temperature, request.top_k, request.seed)
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error))
    return GenerateResponse(text=text)

if __name__ == "__main__":
    # 127.0.0.1 accepts requests only from this computer
    uvicorn.run(app, host="127.0.0.1", port=8000)
