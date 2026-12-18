"""API de suggestion de tags Stack Overflow.

Lancement (depuis la racine du repo, après `python train.py`) : uvicorn api.main:app --reload
Documentation interactive : http://localhost:8000/docs
"""
import io
import os
import threading
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

import pandas as pd
from fastapi import FastAPI, File, HTTPException, Query, Response, UploadFile
from pydantic import BaseModel, Field, field_validator

from src.registry import Registry

ROOT = Path(__file__).parent.parent
MODELS_DIR = Path(os.getenv("MODELS_DIR", ROOT / "models"))
# Versions entraînées depuis l'interface (sur Render gratuit, ce disque est effacé au redémarrage)
CUSTOM_MODELS_DIR = Path(os.getenv("CUSTOM_MODELS_DIR", ROOT / "models" / "custom"))
MAX_CUSTOM_VERSIONS = 5
registry: Registry | None = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global registry
    registry = Registry(MODELS_DIR, CUSTOM_MODELS_DIR)
    yield


app = FastAPI(title="Stack Overflow Tag Suggester", version="3.0", lifespan=lifespan,
              description="Suggère des tags à partir du titre d'une question (TF-IDF + régression logistique).")


class PredictRequest(BaseModel):
    title: str = Field(min_length=3, max_length=300, examples=["How to join two tables in MySQL with PHP"])
    top_k: int = Field(5, ge=1, le=20, description="Nombre de tags candidats renvoyés avec leur score")
    model_version: str | None = Field(None, examples=["v2"], description="Version du modèle (défaut : production)")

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
    model_version: str = Field(description="Version du modèle utilisée")
    inference_ms: float = Field(description="Temps de calcul du modèle (ms)")


def resolve_version(version: str | None) -> str:
    version = version or registry.production
    if version not in registry.metadata:
        raise HTTPException(404, f"Version inconnue : {version} (disponibles : {', '.join(registry.versions)})")
    return version


@app.get("/health")
def health():
    model = registry.get()
    return {"status": "ok", "production": registry.production, "versions": registry.versions,
            "n_tags": len(model.classes), "threshold": model.threshold}


def summary(version):
    meta = {k: v for k, v in registry.metadata[version].items() if k != "per_tag_test"}
    return {**meta, "production": version == registry.production}


@app.get("/models", tags=["versions"])
def list_models():
    """Registre : toutes les versions déployées, leurs hyperparamètres et métriques sur le jeu de test."""
    return {"production": registry.production, "versions": [summary(v) for v in registry.versions]}


@app.get("/models/{version}", tags=["versions"])
def get_model(version: str):
    """Métadonnées complètes d'une version, dont les métriques par tag sur le jeu de test."""
    version = resolve_version(version)
    return {**summary(version), "per_tag_test": registry.metadata[version]["per_tag_test"]}


@app.delete("/models/{version}", status_code=204, tags=["versions"])
def delete_model(version: str):
    """Supprime une version entraînée depuis l'interface (les versions de référence sont protégées)."""
    version = resolve_version(version)
    if not registry.is_custom(version):
        raise HTTPException(403, "Les versions de référence (v1 à v4) ne peuvent pas être supprimées")
    registry.delete(version)
    return Response(status_code=204)


# ---------- Entraînement depuis l'interface ----------

FEATURE_LABELS = {"word+char": "mots + caractères", "char": "caractères seuls", "word": "mots seuls"}


class TrainRequest(BaseModel):
    features: Literal["word+char", "char", "word"] = Field("word+char", description="Variables TF-IDF")
    C: float = Field(0.25, gt=0, le=100, description="Régularisation (plus petit = plus régularisé)")
    threshold: Literal["auto"] | float = Field(
        "auto", description="Seuil de décision : nombre entre 0.05 et 0.95, ou \"auto\" (recalé sur la validation)")
    note: str | None = Field(None, max_length=120, description="Commentaire libre affiché avec la version")

    @field_validator("threshold")
    @classmethod
    def check_threshold(cls, v):
        if v != "auto" and not 0.05 <= v <= 0.95:
            raise ValueError("le seuil doit être compris entre 0.05 et 0.95")
        return v


jobs: dict[str, dict] = {}
_train_lock = threading.Lock()
_dataset = None


def run_training(job, req: TrainRequest):
    global _dataset
    from src.training import Dataset, train_version  # import paresseux : inutile tant qu'on n'entraîne pas

    def progress(fraction, step):
        job.update(progress=round(fraction, 3), step=step, elapsed=round(time.time() - job["started"], 1))

    try:
        progress(0.0, "Chargement des données")
        _dataset = _dataset or Dataset()
        auto = req.threshold == "auto"
        desc = (f"Entraînée depuis l'interface : {FEATURE_LABELS[req.features]}, C = {req.C:g}, "
                f"seuil {'recalé sur la validation' if auto else f'{req.threshold:g}'}")
        spec = {"description": desc + (f" — {req.note}" if req.note else ""), "features": req.features,
                "C": req.C, "threshold": "tuned" if auto else req.threshold}
        model, meta = train_version(_dataset, spec, progress=progress)
        progress(0.99, "Enregistrement de la version")
        registry.add(job["version"], model, meta)
        job.update(status="done", progress=1.0, step="Terminé", elapsed=round(time.time() - job["started"], 1))
    except Exception as e:  # l'erreur est renvoyée à l'interface
        job.update(status="error", error=str(e), step="Erreur")
    finally:
        _train_lock.release()


@app.post("/train", status_code=202, tags=["entraînement"])
def start_training(req: TrainRequest):
    """Lance l'entraînement d'une nouvelle version en arrière-plan ; suivre la progression avec GET /train/{job_id}.

    Même procédure que train.py : ajustement sur le train (validation, seuil auto), puis sur train + validation
    (modèle final, évalué sur le test)."""
    if sum(registry.is_custom(v) for v in registry.versions) >= MAX_CUSTOM_VERSIONS:
        raise HTTPException(409, f"{MAX_CUSTOM_VERSIONS} versions personnalisées au maximum : supprimez-en une")
    if not _train_lock.acquire(blocking=False):
        raise HTTPException(409, "Un entraînement est déjà en cours, patientez qu'il se termine")
    job = {"job_id": uuid.uuid4().hex[:8], "version": registry.next_version(), "status": "running",
           "progress": 0.0, "step": "En attente", "started": time.time(), "elapsed": 0.0, "error": None,
           "params": req.model_dump()}
    jobs[job["job_id"]] = job
    threading.Thread(target=run_training, args=(job, req), daemon=True).start()
    return job


def job_view(job):
    if job["status"] == "running":
        job = {**job, "elapsed": round(time.time() - job["started"], 1)}
    return job


@app.get("/train", tags=["entraînement"])
def last_training():
    """Dernier entraînement lancé (pour reprendre le suivi), ou null."""
    last = max(jobs.values(), key=lambda j: j["started"], default=None)
    return job_view(last) if last else None


@app.get("/train/{job_id}", tags=["entraînement"])
def training_status(job_id: str):
    """Avancement d'un entraînement : status (running / done / error), progress (0 à 1), étape, durée."""
    if job_id not in jobs:
        raise HTTPException(404, "Entraînement inconnu")
    return job_view(jobs[job_id])


@app.post("/predict", response_model=PredictResponse)
def predict(req: PredictRequest):
    version = resolve_version(req.model_version)
    model = registry.get(version)
    start = time.perf_counter()
    result = model.suggest(req.title, top_k=req.top_k)
    return {"title": req.title, **result, "threshold": model.threshold, "model_version": version,
            "inference_ms": round((time.perf_counter() - start) * 1000, 2)}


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
                      top_k: int = Query(5, ge=1, le=20),
                      model_version: str | None = Query(None, description="Version du modèle (défaut : production)")):
    """Batch : suggère des tags pour chaque ligne d'un CSV (colonne `title`).

    Renvoie le même CSV avec deux colonnes ajoutées : `suggested_tags` et `top_<k>` (tag:score).
    """
    version = resolve_version(model_version)
    model = registry.get(version)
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
                    headers={"Content-Disposition": f'attachment; filename="{name}_tags.csv"', "X-Model-Version": version})
