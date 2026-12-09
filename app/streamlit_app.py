"""Interface Streamlit : suggère des tags pour un titre de question en appelant l'API.

Lancement (API démarrée au préalable) : streamlit run app/streamlit_app.py
URL de l'API configurable via la variable d'environnement API_URL (défaut : http://localhost:8000).
"""
import os

import pandas as pd
import requests
import streamlit as st

API_URL = os.getenv("API_URL", "http://localhost:8000").rstrip("/")
EXAMPLES = [
    "How to join two tables in MySQL with PHP",
    "jquery ajax post not working in internet explorer",
    "C# LINQ group by multiple columns",
    "Android app crashes when rotating screen",
    "How to sort a list of dictionaries by value in Python?",
]

st.set_page_config(page_title="Suggestion de tags Stack Overflow", page_icon="🏷️", layout="centered")
st.title("🏷️ Suggestion de tags")
st.caption("Tapez le titre de votre question Stack Overflow : le modèle (TF-IDF + régression logistique) "
           "suggère les tags les plus probables parmi 86.")

if "title" not in st.session_state:
    st.session_state.title = ""


def use_example():
    if st.session_state.example:
        st.session_state.title = st.session_state.example
    st.session_state.example = None


st.text_input("Titre de la question", key="title", max_chars=300,
              placeholder="ex. How to join two tables in MySQL with PHP")
st.pills("Exemples", EXAMPLES, key="example", on_change=use_example)

title = st.session_state.title.strip()
if not title:
    st.stop()
if len(title) < 3:
    st.warning("Le titre doit contenir au moins 3 caractères.")
    st.stop()

try:
    r = requests.post(f"{API_URL}/predict", json={"title": title, "top_k": 5}, timeout=10)
    r.raise_for_status()
except requests.ConnectionError:
    st.error(f"API injoignable sur {API_URL}. Lancez-la avec : `uvicorn api.main:app`")
    st.stop()
except requests.RequestException as e:
    st.error(f"Erreur de l'API : {e}")
    st.stop()

result = r.json()
st.subheader("Tags suggérés")
st.markdown(" ".join(
    f"<span style='background:#e1ecf4;color:#39739d;padding:4px 10px;border-radius:4px;"
    f"margin-right:6px;font-family:monospace'>{tag}</span>" for tag in result["tags"]),
    unsafe_allow_html=True)

st.subheader("Meilleurs candidats")
st.dataframe(
    pd.DataFrame(result["top_k"]).rename(columns={"tag": "Tag", "score": "Probabilité"}),
    column_config={"Probabilité": st.column_config.ProgressColumn(format="%.2f", min_value=0, max_value=1)},
    hide_index=True, width="stretch")
st.caption(f"Un tag est suggéré si sa probabilité dépasse {result['threshold']} (au moins 1, au plus 5).")
