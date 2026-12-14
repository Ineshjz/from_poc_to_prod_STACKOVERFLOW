"""Registre des versions du modèle.

Arborescence :
    models/registry.json          {"production": "v2", "versions": ["v1", "v2"]}
    models/<version>/model.joblib modèle entraîné (TagSuggester)
    models/<version>/metadata.json date, commit, données, hyperparamètres, métriques de test
"""
import json
from pathlib import Path

from src.tagger import TagSuggester

REGISTRY_FILE = "registry.json"


def save_version(models_dir, version, model, metadata):
    vdir = Path(models_dir) / version
    model.save(vdir / "model.joblib")
    metadata = {**metadata, "version": version,
                "model_size_mb": round((vdir / "model.joblib").stat().st_size / 1e6, 1)}
    (vdir / "metadata.json").write_text(json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8")
    return metadata


def write_registry(models_dir, versions, production):
    if production not in versions:
        raise ValueError(f"Version de production inconnue : {production}")
    path = Path(models_dir) / REGISTRY_FILE
    path.write_text(json.dumps({"production": production, "versions": sorted(versions)}, indent=2), encoding="utf-8")


class Registry:
    """Toutes les versions chargées en mémoire, avec leurs métadonnées."""

    def __init__(self, models_dir):
        models_dir = Path(models_dir)
        path = models_dir / REGISTRY_FILE
        if not path.exists():
            raise FileNotFoundError(f"Registre introuvable : {path}. Lancer d'abord `python train.py`.")
        info = json.loads(path.read_text(encoding="utf-8"))
        self.production = info["production"]
        self.models, self.metadata = {}, {}
        for v in info["versions"]:
            self.models[v] = TagSuggester.load(models_dir / v / "model.joblib")
            self.metadata[v] = json.loads((models_dir / v / "metadata.json").read_text(encoding="utf-8"))

    @property
    def versions(self):
        return list(self.models)

    def get(self, version=None):
        return self.models[version or self.production]
