"""Interface Streamlit : suggestion de tags Stack Overflow, traitement CSV et registre des modèles.

Lancement depuis la racine du repo (API démarrée au préalable) : streamlit run app/streamlit_app.py
URL de l'API configurable via la variable d'environnement API_URL (défaut : http://localhost:8000).
"""
import html
import io
import json
import os
import time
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
MIN_OTHER_SCORE = 0.35   # en dessous, un tag candidat n'est pas proposé comme « autre piste »
METRICS = {"micro_f1": "Micro-F1", "macro_f1": "Macro-F1", "precision@3": "Précision@3", "recall@3": "Rappel@3"}
PRIMARY, MUTED, REFERENCE = "#4f46e5", "#94a3b8", "#cbd5e1"
FEATURE_LABELS = {"word+char": "mots + caractères", "char": "caractères seuls", "word": "mots seuls"}

CSS = """
<style>
.block-container {max-width: 1180px; padding-top: 4.2rem;}
h1, h2, h3 {letter-spacing: -0.02em;}
.brand {display: flex; align-items: center; gap: .6rem; font-weight: 700; font-size: 1.15rem;}
.brand .logo {display: grid; place-items: center; width: 2rem; height: 2rem; border-radius: .6rem;
              background: linear-gradient(135deg, #4f46e5, #8b5cf6); color: #fff; font-size: 1rem;}
.muted {opacity: .65; font-size: .9rem;}
.hero-title {font-size: 2rem; font-weight: 700; letter-spacing: -0.03em; margin: .2rem 0 .1rem;}
.hero-sub {opacity: .7; font-size: 1.02rem; margin-bottom: .6rem;}
.chips {display: flex; flex-wrap: wrap; gap: .55rem; margin: .3rem 0 .8rem;}
.chip {display: inline-flex; align-items: center; gap: .55rem; padding: .5rem .85rem; border-radius: 999px;
       font-family: "JetBrains Mono", ui-monospace, monospace; font-size: 1rem; font-weight: 500;
       background: rgba(79, 70, 229, .12); border: 1px solid rgba(79, 70, 229, .35);}
.chip .pct {font-family: Inter, system-ui, sans-serif; font-size: .75rem; font-weight: 600; opacity: .75;}
.chip.alt {background: transparent; border: 1px dashed rgba(148, 163, 184, .7); font-size: .9rem;
           padding: .35rem .75rem;}
.label {font-size: .78rem; font-weight: 600; text-transform: uppercase; letter-spacing: .06em; opacity: .6;
        margin: .6rem 0 .2rem;}
.step {display: flex; gap: .75rem; align-items: flex-start; margin: .55rem 0;}
.step .n {flex: none; display: grid; place-items: center; width: 1.6rem; height: 1.6rem; border-radius: 50%;
          background: rgba(79, 70, 229, .14); font-weight: 700; font-size: .8rem;}
</style>
"""


# ---------- Accès à l'API ----------

def call_api(method, path, **kwargs):
    """Appelle l'API ; en cas d'échec, message clair pour l'utilisateur (+ détail technique replié)."""
    try:
        r = requests.request(method, f"{API_URL}{path}", timeout=90, **kwargs)
    except requests.RequestException:
        st.error("Le service de suggestion ne répond pas. Il redémarre peut-être : réessayez dans une minute.",
                 icon=":material/cloud_off:")
        with st.expander("Détails techniques"):
            st.write(f"API injoignable sur `{API_URL}`. En local : `uvicorn api.main:app`.")
        return None
    if not r.ok:
        detail = r.json().get("detail", r.text) if "json" in r.headers.get("content-type", "") else r.text
        st.error(detail if r.status_code in (404, 413, 422) else "Une erreur est survenue, réessayez.",
                 icon=":material/error:")
        return None
    return r


@st.cache_data(ttl=60, show_spinner=False)
def fetch_registry():
    """Registre des versions exposé par l'API (None si l'API est injoignable)."""
    try:
        r = requests.get(f"{API_URL}/models", timeout=90)
        r.raise_for_status()
        return r.json()
    except requests.RequestException:
        return None


def load_reference(name, key):
    path = ROOT / "artifacts" / name
    return json.loads(path.read_text(encoding="utf-8"))[key] if path.exists() else None


def current_version():
    return st.session_state.get("model_version")


def version_label(v, registry):
    return f"{v} · production" if v == registry["production"] else v


def ink():
    """Couleurs de texte / d'accent des graphiques selon le thème actif (clair ou sombre)."""
    dark = getattr(st.context, "theme", None) is not None and st.context.theme.type == "dark"
    return ("#e6e8ef", "#a5a6fb") if dark else ("#1e2130", PRIMARY)


def pair_colors():
    """Couleurs des versions A et B (paire validée pour les daltonismes, dans chaque thème)."""
    dark = getattr(st.context, "theme", None) is not None and st.context.theme.type == "dark"
    return ("#8b8cf8", "#e76624") if dark else ("#4f46e5", "#f47230")


def fmt_elapsed(seconds):
    seconds = int(seconds or 0)
    return f"{seconds} s" if seconds < 60 else f"{seconds // 60} min {seconds % 60:02d} s"


CHANGES = {  # ce qui distingue chaque version, en une ligne
    "v1": "Modèle du notebook 01",
    "v2": "Seuil abaissé pour suggérer plus de tags",
    "v3": "Caractères seuls (sans les mots)",
    "v4": "Régularisation plus faible (C = 1)",
}


def version_change(v):
    if v.get("custom"):
        hp = v["hyperparameters"]
        return f"Personnalisée : {FEATURE_LABELS.get(hp['features'], hp['features'])}, C = {hp['C']:g}"
    return CHANGES.get(v["version"], v["description"])


def version_caption(v):
    hp = v["hyperparameters"]
    val = v.get("metrics_val", {}).get("micro_f1")
    return f"{version_change(v)} · seuil {hp['threshold']:g}" + (f" · micro-F1 val {val:.3f}" if val else "")


def chips(items, alt_style=False):
    spans = "".join(
        f"<span class='chip{' alt' if alt_style else ''}'>{html.escape(tag)}"
        + (f"<span class='pct'>{score:.0%}</span>" if score is not None else "") + "</span>"
        for tag, score in items)
    return f"<div class='chips'>{spans}</div>"


# ---------- En-tête commun : marque, état de l'API, choix du modèle ----------

def header(registry):
    left, right = st.columns([3, 2], vertical_alignment="center")
    left.markdown("<div class='brand'><span class='logo'>#</span>Tag Suggester"
                  "<span class='muted' style='font-weight:500'>· Stack Overflow</span></div>",
                  unsafe_allow_html=True)
    with right.container(horizontal=True, horizontal_alignment="right", vertical_alignment="center"):
        if registry is None:
            st.badge("API hors ligne", icon=":material/cloud_off:", color="red")
            return
        st.badge("API en ligne", icon=":material/check_circle:", color="green")
        versions = [v["version"] for v in registry["versions"]]
        if current_version() not in versions:
            st.session_state.model_version = registry["production"]
        meta = {v["version"]: v for v in registry["versions"]}
        with st.popover(f"Modèle {version_label(current_version(), registry)}", icon=":material/deployed_code:"):
            st.markdown("**Version du modèle**")
            st.caption("Toutes les prédictions utilisent la version choisie. Comparaison détaillée : page Modèles.")
            st.radio("Version", versions, key="model_version", label_visibility="collapsed",
                     format_func=lambda v: version_label(v, registry),
                     captions=[version_caption(meta[v]) for v in versions])


# ---------- Page 1 : une question ----------

def use_example():
    if st.session_state.example:
        st.session_state.title_input = st.session_state.example
        st.session_state.query = st.session_state.example
    st.session_state.example = None


def scores_chart(top_k, threshold):
    df = pd.DataFrame(top_k).assign(suggéré=lambda d: d.score >= threshold)
    order = list(df.tag)
    base = alt.Chart(df).encode(
        y=alt.Y("tag:N", sort=order, title=None, axis=alt.Axis(labelFontSize=13, labelFont="JetBrains Mono",
                                                                labelLimit=220, minExtent=150,
                                                                ticks=False, domain=False)),
        x=alt.X("score:Q", scale=alt.Scale(domain=[0, 1]), title=None,
                axis=alt.Axis(format="%", tickCount=5, grid=True, gridOpacity=.35, domain=False)),
        tooltip=[alt.Tooltip("tag:N", title="Tag"), alt.Tooltip("score:Q", title="Probabilité", format=".1%")])
    bars = base.mark_bar(cornerRadiusEnd=4, height=16).encode(
        color=alt.Color("suggéré:N", scale=alt.Scale(domain=[True, False], range=[PRIMARY, MUTED]), legend=None))
    text, accent = ink()
    labels = base.mark_text(align="left", dx=5, fontSize=12, color=text).encode(
        text=alt.Text("score:Q", format=".0%"))
    rule = alt.Chart(pd.DataFrame({"x": [threshold]})).mark_rule(strokeDash=[4, 3], color=accent).encode(x="x:Q")
    rule_label = (alt.Chart(pd.DataFrame({"x": [threshold], "t": [f"seuil {threshold}"]}))
                  .mark_text(align="left", dx=4, dy=-6, fontSize=11, color=accent)
                  .encode(x="x:Q", y=alt.value(0), text="t:N"))
    return (bars + labels + rule + rule_label).properties(height=34 * len(df) + 20)


def page_single():
    st.markdown("<div class='hero-title'>Trouvez les bons tags pour votre question</div>"
                "<div class='hero-sub'>Collez le titre de votre question Stack Overflow (en anglais) : "
                "le modèle propose les tags les plus pertinents.</div>", unsafe_allow_html=True)
    st.session_state.setdefault("query", "")

    with st.form("ask", border=False, enter_to_submit=True):
        c1, c2 = st.columns([5, 1], vertical_alignment="bottom")
        c1.text_input("Titre de la question", key="title_input", max_chars=300, label_visibility="collapsed",
                      placeholder="Ex. : How to join two tables in MySQL with PHP")
        if c2.form_submit_button("Suggérer", type="primary", icon=":material/auto_awesome:", width="stretch"):
            st.session_state.query = st.session_state.title_input.strip()
    st.pills("Exemples", EXAMPLES, key="example", on_change=use_example, label_visibility="collapsed")

    query = st.session_state.query
    left, right = st.columns([3, 2], gap="large")
    if not query:
        with right.container(border=True):
            st.markdown("**Comment ça marche ?**")
            for i, txt in enumerate(["Écrivez le titre de votre question, comme sur Stack Overflow.",
                                     "Le modèle estime la probabilité de chacun des 86 tags les plus courants.",
                                     "Les tags au-dessus du seuil de décision vous sont suggérés."], 1):
                st.markdown(f"<div class='step'><span class='n'>{i}</span><span>{txt}</span></div>",
                            unsafe_allow_html=True)
        left.info("Tapez un titre puis appuyez sur **Entrée**, ou essayez un exemple.", icon=":material/lightbulb:")
        return
    if len(query) < 3:
        left.warning("Le titre est un peu court : ajoutez quelques mots.", icon=":material/edit:")
        return

    with st.spinner("Analyse du titre…"):
        r = call_api("POST", "/predict", json={"title": query, "top_k": 8, "model_version": current_version()})
    if r is None:
        return
    res = r.json()
    scores = {t["tag"]: t["score"] for t in res["top_k"]}
    others = [t["tag"] for t in res["top_k"] if t["tag"] not in res["tags"] and t["score"] >= MIN_OTHER_SCORE][:4]

    with left.container(border=True):
        st.markdown("<div class='label'>Tags suggérés</div>", unsafe_allow_html=True)
        st.markdown(chips([(t, scores[t]) for t in res["tags"]]), unsafe_allow_html=True)
        if others:
            st.markdown("<div class='label'>Autres pistes</div>", unsafe_allow_html=True)
            st.markdown(chips([(t, scores[t]) for t in others], alt_style=True), unsafe_allow_html=True)
        st.markdown("<div class='label'>À copier</div>", unsafe_allow_html=True)
        st.code(" ".join(res["tags"]), language=None)
        with st.container(horizontal=True):
            st.badge(f"Modèle {res['model_version']}", icon=":material/deployed_code:", color="violet")
            st.badge(f"Calcul {res['inference_ms']:.0f} ms", icon=":material/bolt:", color="gray")
            st.badge(f"Réponse API {r.elapsed.total_seconds() * 1000:.0f} ms", icon=":material/timer:", color="gray")

    with right.container(border=True):
        st.markdown("**Probabilités du modèle**")
        st.caption("Les 8 tags les plus probables ; en couleur, ceux qui dépassent le seuil de décision.")
        st.altair_chart(scores_chart(res["top_k"], res["threshold"]), width="stretch")


# ---------- Page 2 : fichier CSV ----------

def page_csv():
    st.markdown("<div class='hero-title'>Traiter un fichier de questions</div>"
                "<div class='hero-sub'>Importez un CSV avec une colonne <b>title</b> (une question par ligne) : "
                "chaque ligne reçoit ses tags, à télécharger ensuite.</div>", unsafe_allow_html=True)
    c1, c2 = st.columns([3, 1], vertical_alignment="center")
    file = c1.file_uploader("Fichier CSV", type="csv", label_visibility="collapsed")
    if EXAMPLE_CSV.exists():
        c2.download_button("Fichier modèle", EXAMPLE_CSV.read_bytes(), file_name="questions.csv", mime="text/csv",
                           icon=":material/download:", width="stretch")
    if file is None:
        st.caption("Séparateur , ; ou tabulation détecté automatiquement · 10 000 lignes et 5 Mo maximum.")
        return

    with st.spinner("Analyse des questions…"):
        r = call_api("POST", "/predict/csv", files={"file": (file.name, file.getvalue(), "text/csv")},
                     params={"model_version": current_version()})
    if r is None:
        return
    sep = next((s for s in (";", "\t", ",") if s in r.text.split("\n", 1)[0]), ",")
    df = pd.read_csv(io.StringIO(r.text), sep=sep, dtype=str, keep_default_na=False)
    tagged = df[df.suggested_tags != ""]
    top_tags = tagged.suggested_tags.str.split(", ").explode().value_counts()

    m = st.columns(4)
    m[0].metric("Questions analysées", f"{len(tagged)} / {len(df)}", border=True)
    m[1].metric("Tags par question", f"{top_tags.sum() / max(len(tagged), 1):.1f}", border=True)
    m[2].metric("Tag le plus fréquent", top_tags.index[0] if len(top_tags) else "–", border=True)
    m[3].metric("Temps de traitement", f"{r.elapsed.total_seconds():.2f} s", border=True,
                help=f"Modèle {r.headers.get('x-model-version', '?')}")
    if len(tagged) < len(df):
        st.info(f"{len(df) - len(tagged)} ligne(s) ignorée(s) : titre vide ou trop court.", icon=":material/info:")

    left, right = st.columns([2, 1], gap="large")
    score_col = next(c for c in df.columns if c.startswith("top_"))
    title_col = next(c for c in df.columns if c.strip().lower() in ("title", "titre"))
    with left:
        st.dataframe(df.drop(columns=score_col).rename(columns={title_col: "Question", "suggested_tags": "Tags"}),
                     hide_index=True, width="stretch", height=380)
        st.download_button("Télécharger les résultats", r.content, mime="text/csv", type="primary",
                           file_name=f"{Path(file.name).stem}_tags.csv", icon=":material/download:")
    with right.container(border=True):
        st.markdown("**Tags les plus suggérés**")
        top = top_tags.head(10).rename_axis("tag").reset_index(name="n")
        st.altair_chart(alt.Chart(top).mark_bar(cornerRadiusEnd=4, height=14, color=PRIMARY).encode(
            y=alt.Y("tag:N", sort="-x", title=None, axis=alt.Axis(labelFont="JetBrains Mono", ticks=False,
                                                                   domain=False)),
            x=alt.X("n:Q", title=None, axis=alt.Axis(tickMinStep=1, gridOpacity=.35, domain=False)),
            tooltip=[alt.Tooltip("tag:N", title="Tag"), alt.Tooltip("n:Q", title="Questions")],
        ).properties(height=28 * len(top) + 10), width="stretch")


# ---------- Page 3 : registre, métriques et comparaison ----------

KINDS = ["En production", "Autres versions", "Références"]
SCORES = {"micro_f1": "Micro-F1", "macro_f1": "Macro-F1", "precision@3": "Précision@3", "recall@3": "Rappel@3"}


def comparison_rows(registry):
    """Baseline, versions du registre et BERT, évalués sur le même jeu de test."""
    rows = []
    baseline = load_reference("results_tfidf.json", "baseline")
    if baseline:
        rows.append({"Modèle": "Baseline", "kind": KINDS[2], "micro_f1": baseline["micro_f1"]})
    for v in registry["versions"]:
        rows.append({"Modèle": version_label(v["version"], registry),
                     "kind": KINDS[0] if v["production"] else KINDS[1], "micro_f1": v["metrics_test"]["micro_f1"]})
    bert = load_reference("results_bert.json", "bert")
    if bert:
        rows.append({"Modèle": "BERT", "kind": KINDS[2], "micro_f1": bert["micro_f1"]})
    return pd.DataFrame(rows)


def comparison_chart(df):
    base = alt.Chart(df).encode(
        y=alt.Y("Modèle:N", sort=list(df["Modèle"]), title=None,
                axis=alt.Axis(labelFontSize=13, ticks=False, domain=False, labelLimit=200, minExtent=130)),
        x=alt.X("micro_f1:Q", scale=alt.Scale(domain=[0, 1]), title=None,
                axis=alt.Axis(format="%", tickCount=5, gridOpacity=.35, domain=False)),
        tooltip=["Modèle:N", alt.Tooltip("micro_f1:Q", title="Micro-F1", format=".3f")])
    bars = base.mark_bar(cornerRadiusEnd=4, height=18).encode(
        color=alt.Color("kind:N", scale=alt.Scale(domain=KINDS, range=[PRIMARY, MUTED, REFERENCE]),
                        legend=alt.Legend(orient="top", title=None)))
    labels = base.mark_text(align="left", dx=5, fontSize=12, color=ink()[0]).encode(
        text=alt.Text("micro_f1:Q", format=".3f"))
    return (bars + labels).properties(height=36 * len(df) + 30)


def pair_chart(a, b, meta):
    """Métriques de test des versions A et B, côte à côte."""
    df = pd.DataFrame([{"Métrique": SCORES[m], "Version": v, "Score": meta[v]["metrics_test"][m]}
                       for m in SCORES for v in (a, b)])
    base = alt.Chart(df).encode(
        x=alt.X("Métrique:N", sort=list(SCORES.values()), title=None,
                axis=alt.Axis(labelAngle=0, labelFontSize=13, ticks=False, domain=False)),
        xOffset=alt.XOffset("Version:N", sort=[a, b]),
        y=alt.Y("Score:Q", scale=alt.Scale(domain=[0, 1]), title=None,
                axis=alt.Axis(format="%", tickCount=5, gridOpacity=.35, domain=False)),
        tooltip=["Version:N", "Métrique:N", alt.Tooltip("Score:Q", format=".3f")])
    bars = base.mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4, width=28).encode(
        color=alt.Color("Version:N", sort=[a, b], title=None, legend=alt.Legend(orient="top"),
                        scale=alt.Scale(domain=[a, b], range=list(pair_colors()))))
    labels = base.mark_text(dy=-7, fontSize=11, color=ink()[0]).encode(text=alt.Text("Score:Q", format=".3f"))
    return (bars + labels).properties(height=300)


def compare_versions(registry):
    meta = {v["version"]: v for v in registry["versions"]}
    names = list(meta)
    prod = registry["production"]
    customs = [v for v in names if meta[v].get("custom")]
    default_b = customs[-1] if customs else next((v for v in reversed(names) if v != prod), prod)
    c1, c2 = st.columns(2)
    a = c1.selectbox("Version A", names, index=names.index(prod), key="cmp_a",
                     format_func=lambda v: f"{version_label(v, registry)} — {version_change(meta[v])}")
    b = c2.selectbox("Version B", names, index=names.index(default_b), key="cmp_b",
                     format_func=lambda v: f"{version_label(v, registry)} — {version_change(meta[v])}")
    if a == b:
        st.info("Choisissez deux versions différentes.", icon=":material/compare_arrows:")
        return
    A, B = meta[a], meta[b]

    def params(v):
        hp = v["hyperparameters"]
        mode = "auto" if hp.get("threshold_mode", "manual" if v["version"] == "v1" else "tuned") == "tuned" \
            else "manuel"
        return [FEATURE_LABELS.get(hp.get("features", "word+char"), "?"), f"{hp['C']:g}",
                f"{hp['threshold']:g} ({mode})", f"{v['metrics_val']['micro_f1']:.3f}"]

    left, right = st.columns([2, 3], gap="large")
    with left:
        st.markdown("**Paramètres**")
        st.dataframe(pd.DataFrame({"": ["Variables", "Régularisation C", "Seuil", "Micro-F1 validation"],
                                   a: params(A), b: params(B)}), hide_index=True, width="stretch")
        st.caption("Seuil auto : recalé sur la validation. Manuel : fixé à la main.")
    with right:
        st.markdown("**Métriques sur le test**")
        st.altair_chart(pair_chart(a, b, meta), width="stretch")
    st.markdown(f"**Écart de {b} par rapport à {a}** (test)")
    tiles = st.columns(5)
    for col, (m, label) in zip(tiles, list(SCORES.items()) + [("tags_per_post", "Tags / question")]):
        va, vb = A["metrics_test"][m], B["metrics_test"][m]
        col.metric(label, f"{vb:.3f}", delta=f"{vb - va:+.3f}", border=True,
                   delta_color="off" if m == "tags_per_post" else "normal", help=f"{a} : {va:.3f}")

    q = st.text_input("Tester les deux versions sur une question", value=EXAMPLES[0], key="cmp_q")
    if q.strip():
        cols = st.columns(2)
        for col, v in zip(cols, (a, b)):
            r = call_api("POST", "/predict", json={"title": q, "top_k": 5, "model_version": v})
            if r:
                res = r.json()
                score = {t["tag"]: t["score"] for t in res["top_k"]}
                with col.container(border=True):
                    st.markdown(f"**{version_label(v, registry)}** · seuil {res['threshold']:g}")
                    st.markdown(chips([(t, score[t]) for t in res["tags"]]), unsafe_allow_html=True)


def page_models():
    registry = fetch_registry()
    if registry is None:
        st.error("Le registre est indisponible : l'API ne répond pas.", icon=":material/cloud_off:")
        return
    versions = registry["versions"]
    prod = next(v for v in versions if v["production"])
    n_test = prod["data"]["n_test"]
    st.markdown("<div class='hero-title'>Modèles</div>"
                f"<div class='hero-sub'>{len(versions)} versions, toutes évaluées sur les mêmes "
                f"{n_test} questions de test.</div>", unsafe_allow_html=True)

    st.markdown(f"#### En production : {prod['version']}")
    k = st.columns(3)
    k[0].metric("Micro-F1 (test)", f"{prod['metrics_test']['micro_f1']:.3f}", border=True)
    k[1].metric("Macro-F1 (test)", f"{prod['metrics_test']['macro_f1']:.3f}", border=True)
    k[2].metric("Tags suggérés / question", f"{prod['metrics_test']['tags_per_post']:.2f}", border=True)

    st.markdown("#### Toutes les versions")
    fmt3 = st.column_config.NumberColumn(format="%.3f")
    st.dataframe(pd.DataFrame([{
        "Version": version_label(v["version"], registry), "Ce qui change": version_change(v),
        "Seuil": v["hyperparameters"]["threshold"],
        "Micro-F1 val": v.get("metrics_val", {}).get("micro_f1"),
        **{label: v["metrics_test"][m] for m, label in SCORES.items()},
        "Tags/q.": v["metrics_test"]["tags_per_post"],
    } for v in versions]), hide_index=True, width="stretch", column_config={
        "Micro-F1 val": fmt3, **{label: fmt3 for label in SCORES.values()},
        "Tags/q.": st.column_config.NumberColumn(format="%.2f", help="Tags suggérés par question")})
    st.caption("Colonnes sans « val » : mesurées sur le test. Tags/q. : tags suggérés par question. La production est choisie sur la validation (micro-F1), parmi les versions qui suggèrent un nombre "
               "réaliste de tags ; le test ne sert qu'à la mesure finale. Nouvelles versions : page Entraîner.")

    st.markdown("#### Comparer deux versions")
    compare_versions(registry)

    st.markdown("#### Toutes les versions face aux références (micro-F1 sur le test)")
    st.altair_chart(comparison_chart(comparison_rows(registry)), width="stretch")
    st.caption("Baseline : suggère toujours les 3 tags les plus fréquents. BERT : modèle fine-tuné dans le "
               "notebook 02, non déployé.")


# ---------- Page 4 : entraîner une nouvelle version ----------

def latest_job():
    try:
        r = requests.get(f"{API_URL}/train", timeout=30)
        return r.json() if r.ok else None
    except requests.RequestException:
        return None


def follow_training(job):
    """Barre de progression : interroge l'API chaque seconde jusqu'à la fin de l'entraînement."""
    bar = st.progress(job["progress"], text=f"{job['step']} · {fmt_elapsed(job['elapsed'])}")
    while job["status"] == "running":
        time.sleep(1)
        try:
            job = requests.get(f"{API_URL}/train/{job['job_id']}", timeout=30).json()
        except requests.RequestException:
            continue
        bar.progress(min(job["progress"], 1.0),
                     text=f"{job['version']} · {job['step']} · {fmt_elapsed(job['elapsed'])}")
    fetch_registry.clear()
    st.rerun()  # la nouvelle version apparaît dans le menu de l'en-tête


def use_version(v):
    st.session_state.model_version = v


def delete_version(v):
    requests.delete(f"{API_URL}/models/{v}", timeout=30)
    fetch_registry.clear()


def page_train():
    registry = fetch_registry()
    st.markdown("<div class='hero-title'>Entraîner une nouvelle version</div>"
                "<div class='hero-sub'>Choisissez les paramètres : le modèle est réentraîné avec la même procédure "
                "que les versions de référence, puis ajouté à la liste des modèles.</div>", unsafe_allow_html=True)
    if registry is None:
        st.error("L'API ne répond pas.", icon=":material/cloud_off:")
        return
    meta = {v["version"]: v for v in registry["versions"]}
    prod = meta[registry["production"]]
    job = latest_job()
    running = bool(job and job["status"] == "running")

    left, right = st.columns([3, 2], gap="large")
    with left.container(border=True):
        st.markdown("**Paramètres**")
        features = st.radio("Variables : ce que le modèle lit dans le titre", list(FEATURE_LABELS), key="tr_features",
                            format_func=lambda f: FEATURE_LABELS[f].capitalize(),
                            captions=["Comme la production", "Morceaux de 2 à 5 lettres",
                                      "Mots et paires de mots — entraînement le plus rapide"])
        C = st.select_slider("Régularisation C", options=[0.05, 0.1, 0.25, 0.5, 1.0, 2.0, 5.0, 10.0], value=0.25,
                             key="tr_C", help="Plus C est petit, plus le modèle est prudent. Production : "
                                              f"{prod['hyperparameters']['C']:g}.")
        auto = st.toggle("Seuil automatique (recalé sur la validation)", value=True, key="tr_auto",
                         help="Choisit le seuil pour que le modèle suggère autant de tags que les vraies questions.")
        threshold = "auto" if auto else st.slider(
            "Seuil de décision", 0.10, 0.90, 0.50, 0.025, key="tr_thr",
            help="Probabilité minimale pour suggérer un tag : plus bas = plus de tags suggérés.")
        note = st.text_input("Commentaire (facultatif)", max_chars=120, key="tr_note")
        start = st.button("Lancer l'entraînement", type="primary", icon=":material/model_training:",
                          disabled=running, width="stretch")
    with right.container(border=True):
        st.markdown("**Comment ça se passe ?**")
        for i, txt in enumerate([
                "Entraînement sur le train, évaluation sur la validation (et calcul du seuil s'il est automatique).",
                f"Réentraînement sur train + validation, évaluation sur les {prod['data']['n_test']} questions de test.",
                "La version apparaît dans le menu des modèles. La production ne change pas."], 1):
            st.markdown(f"<div class='step'><span class='n'>{i}</span><span>{txt}</span></div>",
                        unsafe_allow_html=True)
        st.caption("Durée : environ 1 min en local, plusieurs minutes sur le serveur gratuit. Sur l'hébergement "
                   "gratuit, les versions créées ici sont effacées quand le serveur redémarre (après 15 min sans "
                   "visite).")

    if start:
        r = call_api("POST", "/train", json={"features": features, "C": C, "threshold": threshold,
                                              "note": note.strip() or None})
        if r is not None:
            st.rerun()  # réaffiche la page avec le bouton désactivé, puis suit l'entraînement
    if job and job["status"] == "running":
        follow_training(job)
    elif job and job["status"] == "error":
        st.error(f"L'entraînement de {job['version']} a échoué : {job['error']}", icon=":material/error:")
    elif job and job["status"] == "done" and job["version"] in meta:
        v = meta[job["version"]]
        with st.container(border=True):
            st.success(f"Version **{v['version']}** créée en {fmt_elapsed(job['elapsed'])} : elle est disponible "
                       "dans le menu des modèles.", icon=":material/check_circle:")
            st.markdown(f"**Résultats de {v['version']}** (écart par rapport à la production "
                        f"{prod['version']})")
            k = st.columns(3)
            for col, (m, label, src) in zip(k, [("micro_f1", "Micro-F1 validation", "metrics_val"),
                                                ("micro_f1", "Micro-F1 test", "metrics_test"),
                                                ("tags_per_post", "Tags / question (test)", "metrics_test")]):
                val, ref = v[src][m], prod[src][m]
                col.metric(label, f"{val:.3f}", delta=f"{val - ref:+.3f}", border=True,
                           delta_color="off" if m == "tags_per_post" else "normal")
            st.button(f"Utiliser {v['version']} pour les prédictions", on_click=use_version, args=(v["version"],),
                      icon=":material/check:")

    customs = [v for v in registry["versions"] if v.get("custom")]
    if customs:
        st.markdown("#### Versions personnalisées")
        for v in customs:
            c1, c2, c3 = st.columns([1, 4, 1], vertical_alignment="center")
            c1.markdown(f"**{v['version']}**")
            c2.caption(f"{version_change(v)} · seuil {v['hyperparameters']['threshold']:g} · micro-F1 val "
                       f"{v['metrics_val']['micro_f1']:.3f} · test {v['metrics_test']['micro_f1']:.3f}")
            c3.button("Supprimer", key=f"del_{v['version']}", on_click=delete_version, args=(v["version"],),
                      icon=":material/delete:", disabled=running, width="stretch")


# ---------- Application ----------

st.set_page_config(page_title="Tag Suggester", page_icon=":material/sell:", layout="wide")
st.markdown(CSS, unsafe_allow_html=True)
nav = st.navigation([
    st.Page(page_single, title="Suggérer", icon=":material/auto_awesome:", default=True, url_path="suggerer"),
    st.Page(page_csv, title="Fichier CSV", icon=":material/upload_file:", url_path="csv"),
    st.Page(page_models, title="Modèles", icon=":material/monitoring:", url_path="modeles"),
    st.Page(page_train, title="Entraîner", icon=":material/model_training:", url_path="entrainer"),
], position="top")
header(fetch_registry())
st.divider()
nav.run()
