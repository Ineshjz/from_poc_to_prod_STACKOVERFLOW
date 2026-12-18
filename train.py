"""Entraîne les versions de référence du modèle et les enregistre dans le registre models/.

Usage : python train.py   (après 01_tfidf.ipynb, qui produit artifacts/split.csv et results_tfidf.json)

Chaque version est une recette reproductible (variables, régularisation C, seuil), entraînée et évaluée
avec la même procédure (src/training.py) que les versions créées depuis l'interface.
La version de production est désignée par PRODUCTION (choisie sur la validation).
"""
from pathlib import Path

from src.registry import save_version, write_registry
from src.training import Dataset, train_version

MODELS_DIR = Path(__file__).parent / "models"

# features : "word+char", "char" ou "word" ; C : régularisation ; threshold : nombre ou "tuned" (recalé)
VERSIONS = {
    "v1": {"description": "Modèle du notebook 01 : seuil 0.625 qui maximise le micro-F1 de validation "
                          "(mais ne suggère souvent qu'un seul tag)",
           "features": "word+char", "C": 0.25, "threshold": 0.625},
    "v2": {"description": "Même modèle, seuil recalé sur la validation pour suggérer autant de tags "
                          "par question que les vrais posts",
           "features": "word+char", "C": 0.25, "threshold": "tuned"},
    "v3": {"description": "Expérience : n-grammes de caractères seuls (sans les mots), seuil recalé",
           "features": "char", "C": 0.25, "threshold": "tuned"},
    "v4": {"description": "Expérience : régularisation plus faible (C = 1), seuil recalé",
           "features": "word+char", "C": 1.0, "threshold": "tuned"},
}
PRODUCTION = "v2"


def main():
    ds = Dataset()
    cache = {}  # une même recette (données, variables, C) n'est ajustée qu'une fois : v1 et v2 partagent le modèle
    for version, spec in VERSIONS.items():
        model, meta = train_version(ds, spec, cache=cache)
        meta = save_version(MODELS_DIR, version, model, meta)
        print(f"{version} | {spec['features']}, C={spec['C']} | seuil {meta['hyperparameters']['threshold']} "
              f"| micro-F1 val {meta['metrics_val']['micro_f1']:.4f} test {meta['metrics_test']['micro_f1']:.4f} "
              f"| {meta['model_size_mb']} Mo")
    write_registry(MODELS_DIR, VERSIONS, PRODUCTION)
    print(f"Registre écrit : {MODELS_DIR / 'registry.json'} (production : {PRODUCTION})")


if __name__ == "__main__":
    main()
