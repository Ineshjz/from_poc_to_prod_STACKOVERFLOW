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
uvicorn api.main:app                   # terminal 1 : API sur http://localhost:8000 (doc : /docs)
streamlit run app/streamlit_app.py     # terminal 2 : interface sur http://localhost:8501
python -m pytest tests                 # tests de l'API
```
