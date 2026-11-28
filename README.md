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
