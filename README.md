# Suggestion de tags Stack Overflow

Prédire les tags d'une question Stack Overflow à partir de son titre (multi-label) :
TF-IDF + régression logistique, puis fine-tuning de BERT.

## Installation (local, Python 3.10+)

```bash
python -m venv .venv
.venv\Scripts\activate          # Linux/macOS : source .venv/bin/activate
pip install -r requirements.txt
```

## Ordre d'exécution

1. **`01_tfidf.ipynb`** (local) : EDA, baseline, modèle TF-IDF.
   Produit `artifacts/split.csv` et `artifacts/results_tfidf.json`.
2. **`02_bert.ipynb`** (Google Colab, GPU T4) : fine-tuning BERT et tableau comparatif.
   Uploader `stackoverflow_posts.csv`, `artifacts/split.csv` et `artifacts/results_tfidf.json`
   quand la première cellule le demande.

## API et interface Streamlit

```bash
python train.py                        # entraîne le modèle TF-IDF -> models/tfidf.joblib (~30 s)
uvicorn api.main:app                   # terminal 1 : API
streamlit run app/streamlit_app.py     # terminal 2 : interface
python -m pytest tests                 # tests de l'API
```

- Interface Streamlit : http://localhost:8501 (onglets « Une question » et « Fichier CSV (batch) »)
- Documentation interactive de l'API : http://localhost:8000/docs (tester une route : « Try it out » puis « Execute »)

Routes de l'API :
- `GET /health` : état du service
- `POST /predict` : un titre, ex. `{"title": "How to join two tables in MySQL with PHP"}`
- `POST /predict/csv` : batch, CSV avec une colonne `title` (exemple : `examples/questions.csv`) ;
  renvoie le CSV avec les colonnes `suggested_tags` et `top_5`.

```bash
curl -F "file=@examples/questions.csv" http://localhost:8000/predict/csv -o questions_tags.csv
```

## Déploiement sur Render

Application en ligne :
- Interface Streamlit : https://stackoverflow-tags-app.onrender.com
- API (documentation interactive) : https://stackoverflow-tags-api.onrender.com/docs

Le fichier `render.yaml` décrit deux services web (plan gratuit) :
- `stackoverflow-tags-api` : entraîne le modèle au build (`python train.py`) puis lance l'API ;
- `stackoverflow-tags-app` : l'interface Streamlit, qui appelle l'API via la variable `API_URL`.

Sur Render : **New > Blueprint**, choisir ce repo, puis **Apply**. Si l'URL attribuée à l'API
diffère de `https://stackoverflow-tags-api.onrender.com`, mettre à jour `API_URL` dans le service Streamlit.
Sur le plan gratuit, les services se mettent en veille après 15 min sans trafic (premier appel ~1 min).
