"""Interface Streamlit : suggère des tags pour un titre (ou un CSV de titres) en appelant l'API.

Lancement (API démarrée au préalable) : streamlit run app/streamlit_app.py
URL de l'API configurable via la variable d'environnement API_URL (défaut : http://localhost:8000).
"""
import io
import os
from pathlib import Path

import pandas as pd
import requests
import streamlit as st

API_URL = os.getenv("API_URL", "http://localhost:8000").rstrip("/")
EXAMPLE_CSV = Path(__file__).parent.parent / "examples" / "questions.csv"
EXAMPLES = [
    "How to join two tables in MySQL with PHP",
    "jquery ajax post not working in internet explorer",
    "C# LINQ group by multiple columns",
    "Android app crashes when rotating screen",
    "How to sort a list of dictionaries by value in Python?",
]
TAG_STYLE = ("background:#e1ecf4;color:#39739d;padding:4px 10px;border-radius:4px;"
             "margin-right:6px;font-family:monospace")


def call_api(method, path, **kwargs):
    """Appelle l'API ; affiche une erreur lisible et renvoie None en cas d'échec."""
    try:
        r = requests.request(method, f"{API_URL}{path}", timeout=60, **kwargs)
    except requests.ConnectionError:
        st.error(f"API injoignable sur {API_URL}. Lancez-la avec : `uvicorn api.main:app`")
        return None
    if not r.ok:
        detail = r.json().get("detail", r.text) if "json" in r.headers.get("content-type", "") else r.text
        st.error(f"Erreur de l'API ({r.status_code}) : {detail}")
        return None
    return r


def use_example():
    if st.session_state.example:
        st.session_state.title = st.session_state.example
    st.session_state.example = None


def single_tab():
    st.text_input("Titre de la question", key="title", max_chars=300,
                  placeholder="ex. How to join two tables in MySQL with PHP")
    st.pills("Exemples", EXAMPLES, key="example", on_change=use_example)

    title = st.session_state.title.strip()
    if not title:
        return
    if len(title) < 3:
        st.warning("Le titre doit contenir au moins 3 caractères.")
        return
    r = call_api("POST", "/predict", json={"title": title, "top_k": 5})
    if r is None:
        return
    result = r.json()

    st.subheader("Tags suggérés")
    st.markdown(" ".join(f"<span style='{TAG_STYLE}'>{tag}</span>" for tag in result["tags"]),
                unsafe_allow_html=True)
    st.subheader("Meilleurs candidats")
    st.dataframe(
        pd.DataFrame(result["top_k"]).rename(columns={"tag": "Tag", "score": "Probabilité"}),
        column_config={"Probabilité": st.column_config.ProgressColumn(format="%.2f", min_value=0, max_value=1)},
        hide_index=True, width="stretch")
    st.caption(f"Un tag est suggéré si sa probabilité dépasse {result['threshold']} (au moins 1, au plus 5).")


def batch_tab():
    st.write("Déposez un CSV avec une colonne **`title`** (une question par ligne). "
             "Les autres colonnes sont conservées ; séparateur `,` `;` ou tabulation.")
    if EXAMPLE_CSV.exists():
        st.download_button("Télécharger un CSV d'exemple", EXAMPLE_CSV.read_bytes(),
                           file_name="questions.csv", mime="text/csv")

    file = st.file_uploader("Fichier CSV", type="csv")
    if file is None:
        return
    r = call_api("POST", "/predict/csv", files={"file": (file.name, file.getvalue(), "text/csv")})
    if r is None:
        return

    sep = next((s for s in (";", "\t", ",") if s in r.text.split("\n", 1)[0]), ",")
    df = pd.read_csv(io.StringIO(r.text), sep=sep, dtype=str, keep_default_na=False)
    n_ok = (df.suggested_tags != "").sum()
    st.success(f"{n_ok} question(s) traitée(s) sur {len(df)}"
               + (f" ({len(df) - n_ok} titre(s) vide(s) ou trop court(s) ignoré(s))" if n_ok < len(df) else ""))
    st.dataframe(df, hide_index=True, width="stretch")
    st.download_button("Télécharger le résultat (CSV)", r.content, mime="text/csv",
                       file_name=f"{Path(file.name).stem}_tags.csv", type="primary")


st.set_page_config(page_title="Suggestion de tags Stack Overflow", page_icon="🏷️", layout="centered")
st.title("🏷️ Suggestion de tags")
st.caption("Tapez le titre de votre question Stack Overflow : le modèle (TF-IDF + régression logistique) "
           "suggère les tags les plus probables parmi 86.")
st.session_state.setdefault("title", "")

tab_single, tab_batch = st.tabs(["Une question", "Fichier CSV (batch)"])
with tab_single:
    single_tab()
with tab_batch:
    batch_tab()
