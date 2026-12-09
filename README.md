# Suggestion de tags Stack Overflow

Prédire les tags d'une question Stack Overflow à partir de son titre (multi-label, 86 tags).
Le projet part d'un POC en notebooks (TF-IDF puis BERT) et le passe en production :
code en modules, tests, API Flask, Docker et intégration continue.

## Structure

```
data/                     données brutes (stackoverflow_posts.csv)
notebooks/                POC : 01 EDA + TF-IDF (local), 02 BERT (Colab)
src/stackoverflow_tags/   code de production
  config.py               chemins et hyperparamètres
  data.py                 chargement, filtrage des tags rares, split stratifié
  metrics.py              règle de décision (seuil) et métriques
  model.py                TagPredictor : pipeline TF-IDF + LogReg, save/load
  train.py                script d'entraînement
  predict.py              prédiction en ligne de commande
  api.py                  micro-service Flask
tests/                    tests pytest
artifacts/                modèle entraîné et métriques (générés)
```

## Choix du modèle mis en production

| Modèle (jeu de test)      | micro-F1 | macro-F1 | recall@3 |
|---------------------------|---------:|---------:|---------:|
| Baseline (tags fréquents) | 0.142    | 0.007    | 0.228    |
| TF-IDF + LogReg           | 0.564    | **0.524**| **0.691**|
| BERT fine-tuné            | **0.567**| 0.481    | 0.656    |

BERT et TF-IDF sont équivalents en micro-F1, mais TF-IDF est meilleur sur les tags rares (macro-F1),
s'entraîne en ~1 min sur CPU et répond en quelques millisecondes, sans PyTorch ni GPU.
**C'est donc TF-IDF + régression logistique qui est déployé.** BERT reste dans `notebooks/` comme exploration.

## Installation (Python 3.10+)

```bash
python -m venv .venv
.venv\Scripts\activate            # Linux/macOS : source .venv/bin/activate
pip install -r requirements-dev.txt
pip install -e .
```

## Utilisation

```bash
# Entraîner (recherche de C et du seuil sur la validation, évaluation sur le test)
python -m stackoverflow_tags.train
# -> artifacts/model.joblib et artifacts/metrics.json

# Prédire en ligne de commande
python -m stackoverflow_tags.predict "How to join two tables in MySQL with PHP?"

# Lancer l'API en local (http://127.0.0.1:5000)
flask --app stackoverflow_tags.api run

# Tests
pytest
```

## API

| Route           | Description                                         |
|-----------------|-----------------------------------------------------|
| `GET /health`   | état du service                                     |
| `POST /predict` | body `{"title": "..."}` → tags prédits + top 5 scores |
| `GET /`         | formulaire HTML de démonstration                    |

```bash
curl -X POST localhost:5000/predict -H "Content-Type: application/json" \
     -d '{"title": "Segmentation fault when using pointers in C++"}'
# {"title": "...", "tags": ["c", "c++"], "scores": {"c++": 0.91, "c": 0.71, ...}}
```

## Docker

L'image entraîne le modèle pendant le build puis sert l'API avec gunicorn.

```bash
docker build -t stackoverflow-tags .
docker run -p 8000:8000 stackoverflow-tags
```

## Intégration continue

`.github/workflows/tests.yml` : à chaque push, lance les tests, construit l'image Docker et vérifie que l'API répond.

## Notebooks

1. `notebooks/01_tfidf.ipynb` (local) : EDA, baseline, modèle TF-IDF.
2. `notebooks/02_bert.ipynb` (Google Colab, GPU T4) : fine-tuning BERT et comparaison.
   Uploader `data/stackoverflow_posts.csv`, `artifacts/split.csv` et `artifacts/results_tfidf.json`
   quand la première cellule le demande.
