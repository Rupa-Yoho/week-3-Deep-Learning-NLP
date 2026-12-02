import os
from contextlib import asynccontextmanager
from pathlib import Path

import torch
from fastapi import FastAPI
from pydantic import BaseModel, field_validator
from transformers import AutoModelForSequenceClassification, AutoTokenizer

MODEL_DIR = os.environ.get("MODEL_DIR", str(Path(__file__).resolve().parent / "model_out"))
state = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    state["tok"] = AutoTokenizer.from_pretrained(MODEL_DIR)
    state["model"] = AutoModelForSequenceClassification.from_pretrained(MODEL_DIR).eval()
    yield
    state.clear()


app = FastAPI(title="Feedback sentiment classifier", lifespan=lifespan)


class PredictIn(BaseModel):
    text: str

    @field_validator("text")
    @classmethod
    def not_empty(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("text must not be empty")
        return v


class PredictOut(BaseModel):
    label: str
    confidence: float


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/predict", response_model=PredictOut)
def predict(body: PredictIn):
    enc = state["tok"](body.text, return_tensors="pt", truncation=True, max_length=128,return_token_type_ids=False)
    with torch.no_grad():
        probs = torch.softmax(state["model"](**enc).logits, dim=-1)[0]
    idx = int(probs.argmax())
    return PredictOut(label=state["model"].config.id2label[idx], confidence=round(float(probs[idx]), 4))