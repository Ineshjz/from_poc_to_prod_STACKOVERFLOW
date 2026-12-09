"""Micro-service Flask exposant le modèle.

Lancement local :  flask --app stackoverflow_tags.api run
"""
from flask import Flask, jsonify, render_template_string, request

from stackoverflow_tags import config
from stackoverflow_tags.model import TagPredictor

PAGE = """<!doctype html>
<title>Suggestion de tags Stack Overflow</title>
<h1>Suggestion de tags Stack Overflow</h1>
<form method="post">
  <input name="title" size="80" placeholder="Titre de la question" value="{{ title }}" required>
  <button>Suggérer</button>
</form>
{% if result %}
  <p><b>Tags suggérés :</b> {{ result.tags | join(", ") }}</p>
  <ul>{% for tag, score in result.scores.items() %}<li>{{ tag }} : {{ score }}</li>{% endfor %}</ul>
{% endif %}
"""


def create_app(predictor=None):
    app = Flask(__name__)
    app.json.sort_keys = False   # garder les scores du plus probable au moins probable
    # Chargé une seule fois au démarrage (et non à chaque requête)
    predictor = predictor or TagPredictor.load(config.MODEL_PATH)

    @app.get("/health")
    def health():
        return {"status": "ok"}

    @app.post("/predict")
    def predict():
        body = request.get_json(silent=True) or {}
        title = body.get("title")
        if not isinstance(title, str) or not title.strip():
            return jsonify(error="Le champ 'title' (texte non vide) est obligatoire."), 400
        return {"title": title, **predictor.suggest(title)}

    @app.route("/", methods=["GET", "POST"])
    def index():
        title = request.form.get("title", "").strip()
        result = predictor.suggest(title) if title else None
        return render_template_string(PAGE, title=title, result=result)

    return app
