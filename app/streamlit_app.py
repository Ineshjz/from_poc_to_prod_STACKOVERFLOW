"""Interface Streamlit : suggère des tags pour une question (ou un fichier de questions) en appelant l'API.

Lancement depuis la racine du repo (API démarrée au préalable) : streamlit run app/streamlit_app.py
URL de l'API configurable via la variable d'environnement API_URL (défaut : http://localhost:8000).
"""
import html
import io
import json
import os
from pathlib import Path

import altair as alt
import pandas as pd
import requests
import streamlit as st

API_URL = os.getenv("API_URL", "http://localhost:8000").rstrip("/")
ROOT = Path(__file__).parent.parent
EXAMPLE_CSV = ROOT / "examples" / "questions.csv"
EXAMPLES = [
    "How to join two tables in MySQL with PHP",
    "jquery ajax post not working in internet explorer",
    "C# LINQ group by multiple columns",
    "Android app crashes when rotating screen",
    "How to sort a list of dictionaries by value in Python?",
]
MIN_OTHER_SCORE = 0.35   # en dessous, un tag candidat n'est pas montré à l'utilisateur
METRICS = {"micro_f1": "Micro-F1", "macro_f1": "Macro-F1", "precision@3": "Précision@3", "recall@3": "Rappel@3"}
# Palette catégorielle validée (ordre fixe : une couleur par modèle, jamais recyclée)
MODEL_COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17"]

CSS = """
<style>
.block-container {max-width: 1000px; padding-top: 2.5rem;}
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
    r = call_api("POST", "/predict", json={"title": title, "top_k": 8,
                                           "model_version": st.session_state.get("model_version")})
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

    st.caption(f"Modèle **{result['model_version']}** · seuil {result['threshold']} · "
               f"calcul {result['inference_ms']:.1f} ms · réponse de l'API {r.elapsed.total_seconds() * 1000:.0f} ms")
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
        r = call_api("POST", "/predict/csv", files={"file": (file.name, file.getvalue(), "text/csv")},
                     params={"model_version": st.session_state.get("model_version")})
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
    st.caption(f"Modèle **{r.headers.get('x-model-version', '?')}** · "
               f"réponse de l'API {r.elapsed.total_seconds() * 1000:.0f} ms pour {len(df)} lignes")
    if len(tagged) < len(df):
        st.info(f"{len(df) - len(tagged)} ligne(s) ignorée(s) : titre vide ou trop court.")

    score_col = next(c for c in df.columns if c.startswith("top_"))
    title_col = next(c for c in df.columns if c.strip().lower() in ("title", "titre"))
    st.dataframe(df.drop(columns=score_col).rename(columns={title_col: "Question", "suggested_tags": "Tags suggérés"}),
                 hide_index=True, width="stretch")
    st.download_button("Télécharger les résultats", r.content, mime="text/csv", type="primary",
                       file_name=f"{Path(file.name).stem}_tags.csv", icon=":material/download:")


@st.cache_data(ttl=60, show_spinner=False)
def fetch_registry():
    """Registre des versions exposé par l'API (None si l'API est injoignable)."""
    try:
        r = requests.get(f"{API_URL}/models", timeout=60)
        r.raise_for_status()
        return r.json()
    except requests.RequestException:
        return None


@st.cache_data(ttl=60, show_spinner=False)
def fetch_version(version):
    r = requests.get(f"{API_URL}/models/{version}", timeout=60)
    r.raise_for_status()
    return r.json()


def load_reference(name, key):
    path = ROOT / "artifacts" / name
    return json.loads(path.read_text(encoding="utf-8"))[key] if path.exists() else None


def fmt_duration(seconds):
    return f"{seconds:.0f} s" if seconds < 90 else f"{seconds / 60:.0f} min"


def version_label(v, registry):
    return f"{v} (production)" if v == registry["production"] else v


def sidebar(registry):
    with st.sidebar:
        st.markdown("### ⚙️ Modèle utilisé")
        if registry is None:
            st.warning("Registre des modèles indisponible (API injoignable).")
            return
        versions = [v["version"] for v in registry["versions"]]
        if st.session_state.get("model_version") not in versions:
            st.session_state.model_version = registry["production"]
        st.selectbox("Version", versions, key="model_version", format_func=lambda v: version_label(v, registry))
        meta = next(v for v in registry["versions"] if v["version"] == st.session_state.model_version)
        st.caption(meta["description"])
        c1, c2 = st.columns(2)
        c1.metric("Micro-F1 test", f"{meta['metrics_test']['micro_f1']:.3f}")
        c2.metric("Seuil", meta["hyperparameters"]["threshold"])
        st.caption(f"Entraînée le {meta['created_at'][:10]} · commit `{meta.get('git_commit') or '?'}` · "
                   f"{meta['n_train']} posts · {meta['model_size_mb']} Mo")
        st.caption(f"API : [{API_URL}/docs]({API_URL}/docs)")


def comparison_table(registry):
    """Baseline, versions déployées et BERT, sur le même jeu de test."""
    rows = []
    baseline = load_reference("results_tfidf.json", "baseline")
    if baseline:
        rows.append({"Modèle": "Baseline (tags fréquents)", **baseline})
    for v in registry["versions"]:
        rows.append({"Modèle": f"TF-IDF {version_label(v['version'], registry)}", **v["metrics_test"]})
    bert = load_reference("results_bert.json", "bert")
    if bert:
        rows.append({"Modèle": "BERT fine-tuné (non déployé)", **bert})
    return pd.DataFrame(rows).set_index("Modèle")[list(METRICS) + ["hamming_loss"]]


def comparison_chart(table):
    long = (table[list(METRICS)].rename(columns=METRICS).reset_index()
            .melt(id_vars="Modèle", var_name="Métrique", value_name="Score"))
    order = list(table.index)
    return (alt.Chart(long).mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4).encode(
        x=alt.X("Métrique:N", sort=list(METRICS.values()), title=None, axis=alt.Axis(labelAngle=0, labelFontSize=13)),
        xOffset=alt.XOffset("Modèle:N", sort=order),
        y=alt.Y("Score:Q", scale=alt.Scale(domain=[0, 1]), title=None, axis=alt.Axis(format="%", tickCount=5)),
        color=alt.Color("Modèle:N", sort=order, title=None,
                        scale=alt.Scale(domain=order, range=MODEL_COLORS[:len(order)]),
                        legend=alt.Legend(orient="top", columns=2, labelLimit=260)),
        tooltip=["Modèle:N", "Métrique:N", alt.Tooltip("Score:Q", format=".3f")],
    ).properties(height=320))


def models_tab(registry):
    if registry is None:
        st.error("Le registre des modèles est indisponible : l'API ne répond pas.")
        return

    st.markdown("#### Registre des versions")
    st.write("Chaque entraînement (`python train.py`) produit des versions reproductibles, enregistrées dans "
             "`models/<version>/` avec leurs métadonnées. L'API les charge toutes et sert la version de "
             "**production** par défaut ; les autres restent interrogeables (paramètre `model_version`).")
    reg = pd.DataFrame([{
        "Version": v["version"], "Statut": "🟢 production" if v["production"] else "archivée",
        "Entraînée le": v["created_at"][:16].replace("T", " "), "Commit": v.get("git_commit"),
        "Données (sha256)": v["data"]["sha256"], "Posts d'entraînement": v["n_train"],
        "C": v["hyperparameters"]["C"], "Seuil": v["hyperparameters"]["threshold"],
        "Micro-F1": v["metrics_test"]["micro_f1"], "Macro-F1": v["metrics_test"]["macro_f1"],
        "Tags / question": v["metrics_test"]["tags_per_post"], "Taille (Mo)": v["model_size_mb"],
    } for v in registry["versions"]])
    st.dataframe(reg, hide_index=True, width="stretch")
    for v in registry["versions"]:
        st.markdown(f"- **{v['version']}** : {v['description']}")

    st.markdown("#### Comparaison sur le jeu de test")
    table = comparison_table(registry)
    n_test = registry["versions"][0]["data"]["n_test"]
    st.caption(f"Même découpage train / validation / test pour tous les modèles ({n_test} questions de test). "
               "Plus haut = mieux.")
    st.altair_chart(comparison_chart(table), width="stretch")
    st.dataframe(table.rename(columns={**METRICS, "hamming_loss": "Hamming loss (↓)"}).round(4), width="stretch")
    with st.expander("Que mesurent ces métriques ?"):
        st.markdown(
            "- **Micro-F1** : F1 calculé sur l'ensemble des couples (question, tag) ; dominé par les tags fréquents.\n"
            "- **Macro-F1** : moyenne du F1 de chaque tag ; chaque tag compte autant, même les rares.\n"
            "- **Précision@3 / Rappel@3** : parmi les 3 tags les mieux classés, part de bons tags / part des vrais "
            "tags retrouvés (indépendant du seuil).\n"
            "- **Hamming loss** : proportion de décisions tag par tag erronées (plus bas = mieux).")

    st.markdown("#### Pourquoi TF-IDF en production plutôt que BERT ?")
    prod = next(v for v in registry["versions"] if v["production"])
    bert = load_reference("results_bert.json", "bert")
    if bert:
        st.markdown(
            f"- **Qualité équivalente** : micro-F1 {prod['metrics_test']['micro_f1']:.3f} (TF-IDF "
            f"{prod['version']}) contre {bert['micro_f1']:.3f} (BERT), et un macro-F1 **meilleur** pour TF-IDF "
            f"({prod['metrics_test']['macro_f1']:.3f} contre {bert['macro_f1']:.3f}) : il gère mieux les tags rares.\n"
            f"- **Coût** : {prod['model_size_mb']} Mo contre {bert['model_size_mb']} Mo, inférence sur CPU en "
            f"quelques millisecondes, entraînement en {fmt_duration(prod['train_seconds'])} sur CPU (BERT : GPU T4 sur Colab).\n"
            "- **Déploiement** : BERT ne tient pas dans les 512 Mo de RAM du plan gratuit Render.")
    st.markdown(f"Le passage de v1 à v2 ne change pas le modèle mais le **seuil de décision** : v1 maximise le "
                f"micro-F1 mais ne suggère en moyenne que "
                f"{next((v['metrics_test']['tags_per_post'] for v in registry['versions'] if v['version'] == 'v1'), 0):.2f} "
                f"tag par question ; v2 en suggère {prod['metrics_test']['tags_per_post']:.2f}, plus proche des "
                "vrais posts, pour un micro-F1 quasi identique.")

    st.markdown("#### Détail par tag")
    versions = [v["version"] for v in registry["versions"]]
    version = st.selectbox("Version", versions, index=versions.index(registry["production"]),
                           format_func=lambda v: version_label(v, registry), key="per_tag_version")
    per_tag = pd.DataFrame(fetch_version(version)["per_tag_test"]).sort_values("f1", ascending=False)
    st.caption(f"F1 par tag sur le jeu de test ({len(per_tag)} tags). Support = nombre de questions de test "
               f"portant ce tag. {(per_tag.f1 < 0.3).sum()} tags ont un F1 inférieur à 0,3.")
    st.dataframe(
        per_tag.rename(columns={"tag": "Tag", "precision": "Précision", "recall": "Rappel", "f1": "F1",
                                "support": "Support"}),
        column_config={"F1": st.column_config.ProgressColumn(format="%.2f", min_value=0, max_value=1)},
        hide_index=True, width="stretch", height=380)


st.set_page_config(page_title="Suggestion de tags", page_icon="🏷️", layout="centered")
st.markdown(CSS, unsafe_allow_html=True)
st.markdown("<div class='hero'><h1>🏷️ Trouvez les bons tags</h1>"
            "<p>Tapez le titre de votre question : on vous propose les tags qui l'aideront "
            "à trouver une réponse plus vite.</p></div>", unsafe_allow_html=True)
st.session_state.setdefault("title", "")
registry = fetch_registry()
sidebar(registry)

tab_one, tab_many, tab_models = st.tabs(["Une question", "Plusieurs questions", "Modèles & performances"])
with tab_one:
    single_question()
with tab_many:
    many_questions()
with tab_models:
    models_tab(registry)
