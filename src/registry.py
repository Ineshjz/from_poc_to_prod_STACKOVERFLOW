"""Registre des versions du modèle.

Versions de référence (versionnées dans git, produites par train.py) :
    models/registry.json           {"production": "v2", "versions": ["v1", "v2", "v3", "v4"]}
    models/<version>/model.joblib  poids du modèle (identiques entre versions qui ne diffèrent que par le seuil)
    models/<version>/metadata.json date, commit, données, hyperparamètres, métriques de validation et de test
Versions entraînées depuis l'interface (API /train) : même format, dans un dossier séparé (custom_dir),
non versionné.

Pour tenir dans peu de mémoire, seuls les poids de la production et des dernières versions utilisées
restent chargés ; les autres sont rechargés depuis le disque à la demande.
"""
import hashlib
import json
import shutil
import threading
from collections import OrderedDict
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


def file_digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


class Registry:
    def __init__(self, models_dir, custom_dir=None, max_loaded=2):
        self.models_dir = Path(models_dir)
        self.custom_dir = Path(custom_dir) if custom_dir else None
        self.max_loaded = max_loaded
        path = self.models_dir / REGISTRY_FILE
        if not path.exists():
            raise FileNotFoundError(f"Registre introuvable : {path}. Lancer d'abord `python train.py`.")
        info = json.loads(path.read_text(encoding="utf-8"))
        self.production = info["production"]
        self.metadata, self.paths, self.digests = {}, {}, {}
        self._weights = OrderedDict()  # sha256 des poids -> TagSuggester chargé (cache LRU)
        self._lock = threading.RLock()
        for v in info["versions"]:
            self._register(v, self.models_dir / v, custom=False)
        if self.custom_dir and self.custom_dir.exists():
            for vdir in sorted(self.custom_dir.iterdir(), key=lambda d: self._number(d.name)):
                if (vdir / "metadata.json").exists():
                    self._register(vdir.name, vdir, custom=True)
        self.get()  # la production est chargée dès le démarrage

    @staticmethod
    def _number(version):
        return int(version[1:]) if version[1:].isdigit() else 0

    def _register(self, version, vdir, custom):
        meta = json.loads((vdir / "metadata.json").read_text(encoding="utf-8"))
        self.paths[version] = vdir / "model.joblib"
        self.digests[version] = file_digest(self.paths[version])
        self.metadata[version] = {**meta, "weights_sha256": self.digests[version][:12], "custom": custom}

    @property
    def versions(self):
        return list(self.metadata)

    def is_custom(self, version):
        return self.metadata[version]["custom"]

    def next_version(self):
        return f"v{max(self._number(v) for v in self.versions) + 1}"

    def get(self, version=None):
        """Modèle d'une version (poids chargés à la demande, seuil de la version)."""
        version = version or self.production
        with self._lock:
            digest = self.digests[version]
            threshold = self.metadata[version]["hyperparameters"]["threshold"]
            if digest in self._weights:
                self._weights.move_to_end(digest)
            else:
                self._weights[digest] = TagSuggester.load(self.paths[version], threshold)
                self._evict()
            return self._weights[digest].with_threshold(threshold)

    def _evict(self):
        keep = self.digests[self.production]
        while len(self._weights) > self.max_loaded:
            oldest = next(d for d in self._weights if d != keep)
            del self._weights[oldest]

    def add(self, version, model, metadata):
        """Enregistre une version entraînée depuis l'interface (dossier custom_dir)."""
        with self._lock:
            meta = save_version(self.custom_dir, version, model, metadata)
            self._register(version, self.custom_dir / version, custom=True)
            self._weights[self.digests[version]] = model
            self._evict()
            return meta

    def delete(self, version):
        with self._lock:
            if not self.is_custom(version):
                raise ValueError("Seules les versions entraînées depuis l'interface peuvent être supprimées")
            digest = self.digests.pop(version)
            del self.metadata[version], self.paths[version]
            if digest not in self.digests.values():
                self._weights.pop(digest, None)
            shutil.rmtree(self.custom_dir / version, ignore_errors=True)
