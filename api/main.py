"""API de suggestion de tags Stack Overflow.

Lancement (depuis la racine du repo) : uvicorn api.main:app --reload
Documentation interactive : http://localhost:8000/docs
"""
import os
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from pydantic import BaseModel, Field, field_validator

from src.tagger import TagSuggester

MODEL_PATH = Path(os.getenv("MODEL_PATH", Path(__file__).parent.parent / "models" / "tfidf.joblib"))
model: TagSuggester | None = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global model
    if not MODEL_PATH.exists():
        raise RuntimeError(f"Modèle introuvable : {MODEL_PATH}. Lancer d'abord `python train.py`.")
    model = TagSuggester.load(MODEL_PATH)
    yield


app = FastAPI(title="Stack Overflow Tag Suggester", version="1.0", lifespan=lifespan,
              description="Suggère des tags à partir du titre d'une question (TF-IDF + régression logistique).")


class PredictRequest(BaseModel):
    title: str = Field(min_length=3, max_length=300, examples=["How to join two tables in MySQL with PHP"])
    top_k: int = Field(5, ge=1, le=20, description="Nombre de tags candidats renvoyés avec leur score")

    @field_validator("title")
    @classmethod
    def strip_title(cls, v: str) -> str:
        v = v.strip()
        if len(v) < 3:
            raise ValueError("le titre doit contenir au moins 3 caractères")
        return v


class TagScore(BaseModel):
    tag: str
    score: float


class PredictResponse(BaseModel):
    title: str
    tags: list[str] = Field(description="Tags suggérés (au moins 1, au plus 5)")
    top_k: list[TagScore] = Field(description="Meilleurs candidats avec leur probabilité")
    threshold: float = Field(description="Probabilité minimale pour qu'un tag soit suggéré")


@app.get("/health")
def health():
    return {"status": "ok", "n_tags": len(model.classes), "threshold": model.threshold}


@app.post("/predict", response_model=PredictResponse)
def predict(req: PredictRequest):
    return {"title": req.title, **model.suggest(req.title, top_k=req.top_k), "threshold": model.threshold}
