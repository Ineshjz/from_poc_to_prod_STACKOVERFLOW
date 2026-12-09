"""API de suggestion de tags Stack Overflow.

Lancement (depuis la racine du repo) : uvicorn api.main:app --reload
Documentation interactive : http://localhost:8000/docs
"""
import io
import os
from contextlib import asynccontextmanager
from pathlib import Path

import pandas as pd
from fastapi import FastAPI, File, HTTPException, Query, Response, UploadFile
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


MAX_CSV_BYTES = 5_000_000
MAX_CSV_ROWS = 10_000
TITLE_COLUMNS = ("title", "titre")


def read_csv_upload(raw: bytes) -> tuple[pd.DataFrame, str]:
    """Lit le CSV envoyé (UTF-8 ou Latin-1, séparateur , ; ou tabulation déduit de l'en-tête)."""
    try:
        text = raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        text = raw.decode("latin-1")
    header = text.split("\n", 1)[0]
    # Fichier à une seule colonne : séparateur inutilisé, pour ne pas couper les titres contenant des virgules
    sep = next((s for s in (";", "\t", ",") if s in header), "\x1f")
    try:
        df = pd.read_csv(io.StringIO(text), sep=sep, dtype=str, keep_default_na=False)
    except (pd.errors.ParserError, pd.errors.EmptyDataError) as e:
        raise HTTPException(422, f"CSV illisible : {e}")
    return df, ("," if sep == "\x1f" else sep)


@app.post("/predict/csv", response_class=Response,
          responses={200: {"content": {"text/csv": {}}, "description": "Le CSV envoyé, avec les tags suggérés"}})
async def predict_csv(file: UploadFile = File(description="CSV avec une colonne `title`"),
                      top_k: int = Query(5, ge=1, le=20)):
    """Batch : suggère des tags pour chaque ligne d'un CSV (colonne `title`).

    Renvoie le même CSV avec deux colonnes ajoutées : `suggested_tags` et `top_<k>` (tag:score).
    """
    raw = await file.read()
    if len(raw) > MAX_CSV_BYTES:
        raise HTTPException(413, f"Fichier trop volumineux (max {MAX_CSV_BYTES // 1_000_000} Mo)")
    df, sep = read_csv_upload(raw)
    col = next((c for c in df.columns if c.strip().lower() in TITLE_COLUMNS), None)
    if col is None:
        raise HTTPException(422, f"Colonne « title » introuvable dans le fichier (colonnes trouvées : {', '.join(map(str, df.columns))}).")
    if df.empty:
        raise HTTPException(422, "Le CSV ne contient aucune ligne")
    if len(df) > MAX_CSV_ROWS:
        raise HTTPException(413, f"Trop de lignes : {len(df)} (max {MAX_CSV_ROWS})")

    titles = df[col].str.strip()
    valid = titles.str.len() >= 3          # titres vides ou trop courts : colonnes laissées vides
    df["suggested_tags"], df[f"top_{top_k}"] = "", ""
    if valid.any():
        results = model.suggest_many(titles[valid].tolist(), top_k=top_k)
        df.loc[valid, "suggested_tags"] = [", ".join(r["tags"]) for r in results]
        df.loc[valid, f"top_{top_k}"] = [", ".join(f"{t['tag']}:{t['score']:.2f}" for t in r["top_k"])
                                         for r in results]

    name = Path(file.filename or "questions.csv").stem
    return Response(df.to_csv(index=False, sep=sep), media_type="text/csv",
                    headers={"Content-Disposition": f'attachment; filename="{name}_tags.csv"'})
