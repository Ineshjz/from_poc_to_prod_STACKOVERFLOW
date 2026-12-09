FROM python:3.12-slim

WORKDIR /app

# Les dépendances d'abord : cette couche reste en cache tant que requirements.txt ne change pas
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY pyproject.toml .
COPY src/ src/
COPY data/ data/
RUN pip install --no-cache-dir --no-deps -e .

# Le modèle est entraîné pendant le build (pas de fichier binaire dans git)
RUN python -m stackoverflow_tags.train

EXPOSE 8000
CMD ["gunicorn", "--bind", "0.0.0.0:8000", "--workers", "2", "stackoverflow_tags.api:create_app()"]
