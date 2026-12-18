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
python train.py                        # (optionnel) ré-entraîne les versions -> registre models/ (~1 min)
uvicorn api.main:app                   # terminal 1 : API
streamlit run app/streamlit_app.py     # terminal 2 : interface
python -m pytest tests                 # tests de l'API
```

- Interface Streamlit : http://localhost:8501 (onglets « Une question », « Plusieurs questions » et
  « Modèles & performances » ; version du modèle choisie dans la barre latérale)
- Documentation interactive de l'API : http://localhost:8000/docs (tester une route : « Try it out » puis « Execute »)

Routes de l'API :
- `GET /health` : état du service et version de production
- `GET /models` : registre des versions (date, commit, empreinte des données, hyperparamètres, métriques de test)
- `GET /models/{version}` : détail d'une version, dont le F1 par tag
- `POST /predict` : un titre, ex. `{"title": "How to join two tables in MySQL with PHP"}` ;
  champ optionnel `model_version` (défaut : production)
- `POST /predict/csv` : batch, CSV avec une colonne `title` (exemple : `examples/questions.csv`) ;
  renvoie le CSV avec les colonnes `suggested_tags` et `top_5`.

```bash
curl -F "file=@examples/questions.csv" http://localhost:8000/predict/csv -o questions_tags.csv
```

## Versioning du modèle

`train.py` entraîne chaque version décrite dans `VERSIONS` et l'enregistre dans le registre :

```
models/registry.json           {"production": "v2", "versions": ["v1", "v2"]}
models/<version>/model.joblib  modèle entraîné
models/<version>/metadata.json date, commit git, sha256 des données, hyperparamètres, métriques de test
```

| Version | Description | Seuil | Micro-F1 test | Macro-F1 test | Tags / question |
|---|---|---|---|---|---|
| v1 | modèle du notebook 01 (seuil qui maximise le micro-F1) | 0.625 | 0.564 | 0.524 | 1.28 |
| v2 (production) | même modèle, seuil recalé pour suggérer autant de tags que les vrais posts | 0.525 | 0.562 | 0.536 | 1.53 |

Les modèles sont versionnés dans git (26 Mo par version) : Render les charge tels quels, sans ré-entraîner.
Pour publier une nouvelle version : l'ajouter dans `VERSIONS`, changer `PRODUCTION` si besoin,
lancer `python train.py` en local, puis committer `models/` et pousser.
`requirements-app.txt` fige les versions (notamment scikit-learn) avec lesquelles les modèles ont été sérialisés.
BERT (`02_bert.ipynb`, micro-F1 0.567, macro-F1 0.481) sert de référence : 440 Mo, il ne tient pas
dans la RAM du plan gratuit Render. Ses métriques sont dans `artifacts/results_bert.json`.

## Déploiement sur Render

Application en ligne :
- Interface Streamlit : https://stackoverflow-tags-app.onrender.com
- API (documentation interactive) : https://stackoverflow-tags-api.onrender.com/docs

Le fichier `render.yaml` décrit deux services web (plan gratuit) :
- `stackoverflow-tags-api` : charge les modèles versionnés de `models/` et lance l'API ;
- `stackoverflow-tags-app` : l'interface Streamlit, qui appelle l'API via la variable `API_URL`.

Sur Render : **New > Blueprint**, choisir ce repo, puis **Apply**. Si l'URL attribuée à l'API
diffère de `https://stackoverflow-tags-api.onrender.com`, mettre à jour `API_URL` dans le service Streamlit.
Sur le plan gratuit, les services se mettent en veille après 15 min sans trafic (premier appel ~1 min).
