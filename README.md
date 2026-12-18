# Suggestion de tags Stack Overflow

Prédire les tags d'une question Stack Overflow à partir de son titre (multi-label) :
TF-IDF + régression logistique, puis fine-tuning de BERT.

**Application en ligne : https://stackoverflow-tags-app.onrender.com**
(API : https://stackoverflow-tags-api.onrender.com/docs — premier chargement ~1 min si le service est en veille)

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

- Interface Streamlit : http://localhost:8501 (voir [Interface](#interface))
- Documentation interactive de l'API : http://localhost:8000/docs (tester une route : « Try it out » puis « Execute »)

Routes de l'API :
- `GET /health` : état du service et version de production
- `GET /models` : registre des versions (date, commit, empreinte des données, hyperparamètres,
  métriques de validation et de test)
- `GET /models/{version}` : détail d'une version, dont le F1 par tag
- `POST /predict` : un titre, ex. `{"title": "How to join two tables in MySQL with PHP"}` ;
  champ optionnel `model_version` (défaut : production)
- `POST /predict/csv` : batch, CSV avec une colonne `title` (exemple : `examples/questions.csv`) ;
  renvoie le CSV avec les colonnes `suggested_tags` et `top_5`.
- `POST /train` : entraîne une nouvelle version en arrière-plan, ex. `{"features": "word", "C": 0.5,
  "threshold": "auto"}` (`features` : `word+char`, `char` ou `word` ; `threshold` : `"auto"` ou un nombre
  entre 0.05 et 0.95). Répond 202 avec un `job_id` ; 409 si un entraînement tourne déjà ou si 5 versions
  personnalisées existent.
- `GET /train/{job_id}` : avancement (`progress` de 0 à 1, étape, durée) ; `GET /train` : dernier entraînement
- `DELETE /models/{version}` : supprime une version personnalisée (les versions v1 à v4 sont protégées)

```bash
curl -F "file=@examples/questions.csv" http://localhost:8000/predict/csv -o questions_tags.csv
```

## Interface

Interface Streamlit (`app/streamlit_app.py`) en quatre pages, avec une barre de navigation en haut.
L'en-tête, commun aux pages, affiche l'état de l'API et un menu de **version du modèle** :
toutes les prédictions utilisent la version choisie (production par défaut). Chaque version y est décrite
en une ligne : ce qui change, son seuil et son micro-F1 de validation.

![Choix de la version du modèle](docs/choix_modele.png)
 Le thème clair ou sombre
suit le réglage du système ; il est défini dans `.streamlit/config.toml` (police Inter, couleurs, rayons).

**Suggérer** : saisir un titre (ou cliquer un exemple) puis Entrée. Les tags suggérés s'affichent avec leur
probabilité, suivis des « autres pistes » et d'une ligne à copier. À droite, le graphique des 8 tags les plus
probables montre le seuil de décision. Sous les résultats : version utilisée, temps de calcul du modèle et
temps de réponse de l'API.

![Page Suggérer](docs/suggerer.png)

**Fichier CSV** : importer un CSV avec une colonne `title` (séparateur `,` `;` ou tabulation détecté ;
10 000 lignes et 5 Mo maximum ; un fichier modèle est téléchargeable). La page affiche 4 indicateurs
(questions analysées, tags par question, tag le plus fréquent, temps de traitement), le tableau des
résultats, les tags les plus suggérés, et un bouton pour télécharger le CSV enrichi.

![Page Fichier CSV](docs/fichier_csv.png)

**Modèles** : la version en production, puis le tableau de toutes les versions avec toutes leurs
métriques (micro-F1 de validation ; micro-F1, macro-F1, précision@3, rappel@3 et tags par question sur le
test). La section **Comparer deux versions** met côte à côte deux versions choisies : paramètres, graphique
des métriques, écarts de B par rapport à A, et les tags que chacune suggère pour une même question.
Enfin, le micro-F1 de toutes les versions face à la baseline et à BERT.

![Page Modèles](docs/modeles.png)

**Entraîner** : choisir les paramètres (variables lues dans le titre, régularisation C, seuil automatique
ou manuel, commentaire), puis lancer. Une barre de progression suit l'entraînement, qui reprend la
procédure de `train.py` : entraînement sur le train et évaluation sur la validation (calcul du seuil s'il est
automatique), puis réentraînement sur train + validation et évaluation sur le test. La nouvelle version
(v5, v6…) apparaît alors dans le menu des versions et sur la page Modèles, avec ses écarts par rapport à
la production. La production ne change pas. Les versions personnalisées peuvent être supprimées.
Elles sont enregistrées dans `models/custom/` (ignoré par git). Sur Render, le disque n'est pas persistant :
elles disparaissent au redémarrage du service (mise en veille après 15 min sans visite).

## Versioning du modèle

`train.py` entraîne chaque version décrite dans `VERSIONS` et l'enregistre dans le registre :

```
models/registry.json           {"production": "v2", "versions": ["v1", "v2", "v3", "v4"]}
models/<version>/model.joblib  poids du modèle (le seuil est dans les métadonnées)
models/<version>/metadata.json date, commit git, sha256 des données, hyperparamètres,
                               métriques de validation et de test (globales et par tag)
```

| Version | Variables | C | Seuil | Micro-F1 val | Micro-F1 test | Macro-F1 test | Tags / question |
|---|---|---|---|---|---|---|---|
| v1 | mots + caractères | 0.25 | 0.625 (max micro-F1) | 0.576 | 0.564 | 0.524 | 1.28 |
| **v2 (production)** | mots + caractères | 0.25 | 0.525 (recalé) | **0.558** | 0.562 | 0.536 | 1.53 |
| v3 | caractères seuls | 0.25 | 0.55 (recalé) | 0.524 | 0.550 | 0.544 | 1.62 |
| v4 | mots + caractères | 1 | 0.475 (recalé) | 0.556 | 0.568 | 0.537 | 1.57 |

**Règle de mise en production** : choisie sur la validation, jamais sur le test. Parmi les versions dont le
seuil est recalé pour suggérer un nombre réaliste de tags (v2, v3, v4), on garde le meilleur micro-F1 de
validation : v2. L'avance de v4 sur le test (+0.006) relève du bruit sur 826 questions.
v1 et v2 partagent les mêmes poids (fichiers identiques) : l'API ne les charge qu'une fois et git ne les stocke
qu'une fois ; les 4 versions tiennent dans ~320 Mo de RAM.

Les modèles sont versionnés dans git (26 Mo par version) : Render les charge tels quels, sans ré-entraîner.
Pour publier une nouvelle version : l'ajouter dans `VERSIONS`, changer `PRODUCTION` si besoin,
lancer `python train.py` en local, puis committer `models/` et pousser. `train.py` et la route `/train`
partagent le même code d'entraînement (`src/training.py`).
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
