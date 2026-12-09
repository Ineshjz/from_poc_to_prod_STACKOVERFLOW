"""Interface Streamlit : suggère des tags pour une question (ou un fichier de questions) en appelant l'API.

Lancement depuis la racine du repo (API démarrée au préalable) : streamlit run app/streamlit_app.py
URL de l'API configurable via la variable d'environnement API_URL (défaut : http://localhost:8000).
"""
import html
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
MIN_OTHER_SCORE = 0.35   # en dessous, un tag candidat n'est pas montré à l'utilisateur

CSS = """
<style>
.block-container {max-width: 760px; padding-top: 2.5rem;}
.hero h1 {font-size: 2.1rem; margin-bottom: .2rem;}
.hero p {color: #6a737c; font-size: 1.05rem; margin-top: 0;}
.tags {display: flex; flex-wrap: wrap; gap: .5rem; margin: .4rem 0 1rem;}
.tag {display: inline-flex; align-items: center; gap: .45rem; padding: .35rem .8rem; border-radius: 6px;
      font-family: ui-monospace, Menlo, Consolas, monospace; font-size: .95rem;}
.tag.main {background: #E1ECF4; color: #2C5877; font-size: 1.05rem; padding: .45rem .95rem;}
.tag.other {background: #F6F7F8; color: #525960; border: 1px dashed #C8CCD0;}
.tag .conf {font-family: system-ui, sans-serif; font-size: .72rem; color: #5C7A92;
            background: rgba(255,255,255,.7); border-radius: 4px; padding: .05rem .35rem;}
.section-label {font-weight: 600; margin: 1.2rem 0 .2rem;}
.hint {color: #6a737c; font-size: .9rem;}
</style>
"""


def call_api(method, path, **kwargs):
    """Appelle l'API ; en cas d'échec, message simple pour l'utilisateur (+ détail technique replié)."""
    try:
        r = requests.request(method, f"{API_URL}{path}", timeout=60, **kwargs)
    except requests.ConnectionError:
        st.error("Le service de suggestion est indisponible pour le moment. Réessayez dans un instant.")
        with st.expander("Détails techniques"):
            st.write(f"API injoignable sur `{API_URL}`. Lancez-la avec `uvicorn api.main:app`.")
        return None
    if not r.ok:
        detail = r.json().get("detail", r.text) if "json" in r.headers.get("content-type", "") else r.text
        st.error(detail if r.status_code in (413, 422) else "Une erreur est survenue, réessayez.")
        return None
    return r


def confidence(score):
    return "très probable" if score >= 0.8 else "probable"


def chips(items, kind):
    spans = []
    for tag, label in items:
        conf = f"<span class='conf'>{label}</span>" if label else ""
        spans.append(f"<span class='tag {kind}'>{html.escape(tag)}{conf}</span>")
    return f"<div class='tags'>{''.join(spans)}</div>"


def use_example():
    if st.session_state.example:
        st.session_state.title = st.session_state.example
    st.session_state.example = None


def single_question():
    st.text_input("Titre de votre question", key="title", max_chars=300,
                  placeholder="Ex. : How to join two tables in MySQL with PHP")
    st.pills("Pas d'idée ? Essayez un exemple :", EXAMPLES, key="example", on_change=use_example)

    title = st.session_state.title.strip()
    if not title:
        st.markdown("<p class='hint'>Écrivez le titre en anglais, comme sur Stack Overflow, "
                    "puis appuyez sur Entrée.</p>", unsafe_allow_html=True)
        return
    if len(title) < 3:
        st.warning("Votre titre est un peu court : ajoutez quelques mots.")
        return
    r = call_api("POST", "/predict", json={"title": title, "top_k": 8})
    if r is None:
        return
    result = r.json()
    scores = {t["tag"]: t["score"] for t in result["top_k"]}
    others = [t["tag"] for t in result["top_k"]
              if t["tag"] not in result["tags"] and t["score"] >= MIN_OTHER_SCORE][:4]

    st.markdown("<div class='section-label'>Tags suggérés</div>", unsafe_allow_html=True)
    st.markdown(chips([(t, confidence(scores[t])) for t in result["tags"]], "main"), unsafe_allow_html=True)
    if others:
        st.markdown("<div class='section-label'>Autres tags possibles</div>", unsafe_allow_html=True)
        st.markdown(chips([(t, None) for t in others], "other"), unsafe_allow_html=True)

    st.caption("À copier dans votre question :")
    st.code(" ".join(result["tags"]), language=None)

    with st.expander("Comment ces tags sont-ils choisis ?"):
        st.write("Le modèle a appris à partir de plus de 4 000 questions Stack Overflow déjà étiquetées. "
                 "Il estime, pour chacun des 86 tags les plus courants, la probabilité qu'il corresponde "
                 "à votre titre. Ce sont des suggestions : gardez celles qui décrivent bien votre question.")
        st.dataframe(
            pd.DataFrame(result["top_k"]).rename(columns={"tag": "Tag", "score": "Confiance"}),
            column_config={"Confiance": st.column_config.ProgressColumn(format="percent", min_value=0, max_value=1)},
            hide_index=True, width="stretch")


def many_questions():
    st.write("Vous avez plusieurs questions ? Importez-les en une fois dans un fichier **CSV** "
             "(exportable depuis Excel) : une question par ligne, dans une colonne nommée **title**.")
    if EXAMPLE_CSV.exists():
        st.download_button("Télécharger un fichier modèle", EXAMPLE_CSV.read_bytes(),
                           file_name="questions.csv", mime="text/csv", icon=":material/download:")

    file = st.file_uploader("Votre fichier", type="csv", label_visibility="collapsed")
    if file is None:
        return
    with st.spinner("Analyse des questions…"):
        r = call_api("POST", "/predict/csv", files={"file": (file.name, file.getvalue(), "text/csv")})
    if r is None:
        return

    sep = next((s for s in (";", "\t", ",") if s in r.text.split("\n", 1)[0]), ",")
    df = pd.read_csv(io.StringIO(r.text), sep=sep, dtype=str, keep_default_na=False)
    tagged = df[df.suggested_tags != ""]
    top_tags = tagged.suggested_tags.str.split(", ").explode().value_counts()

    c1, c2, c3 = st.columns(3)
    c1.metric("Questions analysées", f"{len(tagged)} / {len(df)}")
    c2.metric("Tags par question", f"{top_tags.sum() / max(len(tagged), 1):.1f}")
    c3.metric("Tag le plus fréquent", top_tags.index[0] if len(top_tags) else "–")
    if len(tagged) < len(df):
        st.info(f"{len(df) - len(tagged)} ligne(s) ignorée(s) : titre vide ou trop court.")

    score_col = next(c for c in df.columns if c.startswith("top_"))
    title_col = next(c for c in df.columns if c.strip().lower() in ("title", "titre"))
    st.dataframe(df.drop(columns=score_col).rename(columns={title_col: "Question", "suggested_tags": "Tags suggérés"}),
                 hide_index=True, width="stretch")
    st.download_button("Télécharger les résultats", r.content, mime="text/csv", type="primary",
                       file_name=f"{Path(file.name).stem}_tags.csv", icon=":material/download:")


st.set_page_config(page_title="Suggestion de tags", page_icon="🏷️", layout="centered")
st.markdown(CSS, unsafe_allow_html=True)
st.markdown("<div class='hero'><h1>🏷️ Trouvez les bons tags</h1>"
            "<p>Tapez le titre de votre question : on vous propose les tags qui l'aideront "
            "à trouver une réponse plus vite.</p></div>", unsafe_allow_html=True)
st.session_state.setdefault("title", "")

tab_one, tab_many = st.tabs(["Une question", "Plusieurs questions"])
with tab_one:
    single_question()
with tab_many:
    many_questions()
