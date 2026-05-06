from __future__ import annotations

from fastapi import FastAPI
from pydantic import BaseModel

from src.config import load_config
from src.inference.generator import DISCLAIMER, generate
from src.training.checkpointing import latest_checkpoint


app = FastAPI(title="Indian Patent Law LLM")
CONFIG_PATH = "config/debug.yaml"


class GenerateRequest(BaseModel):
    prompt: str
    max_new_tokens: int = 80
    temperature: float = 0.8
    top_k: int | None = 40
    top_p: float | None = 0.95
    seed: int | None = None


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "disclaimer": DISCLAIMER}


@app.get("/checkpoints")
def checkpoints() -> dict:
    config = load_config(CONFIG_PATH)
    latest = latest_checkpoint(config.paths.checkpoint_dir)
    return {"latest": str(latest) if latest else None}


@app.post("/generate")
def generate_endpoint(request: GenerateRequest) -> dict:
    text = generate(
        CONFIG_PATH,
        request.prompt,
        request.max_new_tokens,
        request.temperature,
        request.top_k,
        request.top_p,
        request.seed,
    )
    return {"prompt": request.prompt, "generated_text": text, "disclaimer": DISCLAIMER}
