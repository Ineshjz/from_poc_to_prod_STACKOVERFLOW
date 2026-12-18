"""Les versions entraînées pendant les tests vont dans un dossier temporaire, pas dans models/custom."""
import os
import tempfile

os.environ["CUSTOM_MODELS_DIR"] = tempfile.mkdtemp(prefix="custom_models_")
