"""Interface Streamlit : suggestion de tags Stack Overflow, traitement CSV et registre des modèles.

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
MIN_OTHER_SCORE = 0.35   # en dessous, un tag candidat n'est pas proposé comme « autre piste »
METRICS = {"micro_f1": "Micro-F1", "macro_f1": "Macro-F1", "precision@3": "Précision@3", "recall@3": "Rappel@3"}
PRIMARY, MUTED, REFERENCE = "#4f46e5", "#94a3b8", "#cbd5e1"
FEATURES = {"word+char": "mots + caractères", "char": "caractères seuls"}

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
.big {font-size: 1.9rem; font-weight: 700; letter-spacing: -0.02em; line-height: 1.1;}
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


@st.cache_data(ttl=60, show_spinner=False)
def fetch_version(version):
    r = requests.get(f"{API_URL}/models/{version}", timeout=90)
    r.raise_for_status()
    return r.json()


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


def version_caption(v):
    """Ce qui distingue une version : sa description, ses paramètres et son score de validation."""
    hp = v["hyperparameters"]
    val = v.get("metrics_val", {}).get("micro_f1")
    return (f"{v['description']}  \nVariables : {FEATURES.get(hp.get('features', 'word+char'), '?')} · "
            f"C = {hp['C']:g} · seuil {hp['threshold']:g}"
            + (f" · micro-F1 val {val:.3f}" if val is not None else ""))


def fmt_duration(seconds):
    return f"{seconds:.0f} s" if seconds < 90 else f"{seconds / 60:.0f} min"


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


# ---------- Page 3 : registre et performances ----------

COMPARE = {  # métrique -> (nom simple, explication)
    "micro_f1": ("Score global", "Score principal (micro-F1) : combine la justesse des tags suggérés et la part des "
                 "vrais tags retrouvés, sur l'ensemble des questions."),
    "macro_f1": ("Score par tag", "Même score calculé tag par tag puis moyenné (macro-F1) : un tag rare compte "
                 "autant qu'un tag fréquent."),
    "precision@3": ("Justesse du top 3", "Parmi les 3 tags les mieux classés par le modèle, part de tags corrects."),
    "recall@3": ("Couverture du top 3", "Part des vrais tags de la question qui figurent dans les 3 tags les mieux "
                 "classés."),
}
KINDS = ["En production", "Autres versions", "Points de comparaison"]


def comparison_rows(registry):
    """Baseline, versions du registre et BERT, évalués sur le même jeu de test."""
    rows = []
    baseline = load_reference("results_tfidf.json", "baseline")
    if baseline:
        rows.append({"Modèle": "Baseline (3 tags les + fréquents)", "kind": KINDS[2], **baseline})
    for v in registry["versions"]:
        rows.append({"Modèle": version_label(v["version"], registry),
                     "kind": KINDS[0] if v["production"] else KINDS[1], **v["metrics_test"]})
    bert = load_reference("results_bert.json", "bert")
    if bert:
        rows.append({"Modèle": "BERT (non déployé)", "kind": KINDS[2], **bert})
    return pd.DataFrame(rows)


def comparison_chart(df, metric):
    colors = alt.Scale(domain=KINDS, range=[PRIMARY, MUTED, REFERENCE])
    base = alt.Chart(df).encode(
        y=alt.Y("Modèle:N", sort=list(df["Modèle"]), title=None,
                axis=alt.Axis(labelFontSize=13, ticks=False, domain=False, labelLimit=260, minExtent=230)),
        x=alt.X(f"{metric}:Q", scale=alt.Scale(domain=[0, 1]), title=None,
                axis=alt.Axis(format="%", tickCount=5, gridOpacity=.35, domain=False)),
        tooltip=["Modèle:N", alt.Tooltip(f"{metric}:Q", title=COMPARE[metric][0], format=".3f")])
    bars = base.mark_bar(cornerRadiusEnd=4, height=18).encode(
        color=alt.Color("kind:N", scale=colors, legend=alt.Legend(orient="top", title=None)))
    labels = base.mark_text(align="left", dx=5, fontSize=12, color=ink()[0]).encode(
        text=alt.Text(f"{metric}:Q", format=".3f"))
    return (bars + labels).properties(height=36 * len(df) + 30)


def page_models():
    registry = fetch_registry()
    st.markdown("<div class='hero-title'>Registre des modèles</div>"
                "<div class='hero-sub'>Chaque version est une recette reproductible (données, variables, "
                "hyperparamètres, seuil) entraînée par <code>train.py</code> et évaluée sur le même jeu de test."
                "</div>", unsafe_allow_html=True)
    if registry is None:
        st.error("Le registre est indisponible : l'API ne répond pas.", icon=":material/cloud_off:")
        return
    versions = registry["versions"]
    prod = next(v for v in versions if v["production"])

    st.markdown(f"#### En production : {prod['version']}")
    st.caption(prod["description"])
    k = st.columns(5)
    k[0].metric("Micro-F1 (test)", f"{prod['metrics_test']['micro_f1']:.3f}", border=True)
    k[1].metric("Macro-F1 (test)", f"{prod['metrics_test']['macro_f1']:.3f}", border=True)
    k[2].metric("Rappel@3 (test)", f"{prod['metrics_test']['recall@3']:.3f}", border=True)
    k[3].metric("Tags / question", f"{prod['metrics_test']['tags_per_post']:.2f}", border=True)
    k[4].metric("Taille", f"{prod['model_size_mb']:.0f} Mo", border=True,
                help=f"Entraîné en {fmt_duration(prod['train_seconds'])} sur CPU")

    st.markdown("#### Versions")
    reg = pd.DataFrame([{
        "Version": v["version"], "Statut": "● production" if v["production"] else "expérience / archivée",
        "Variables": FEATURES.get(v["hyperparameters"].get("features", "word+char"), "?"),
        "C": v["hyperparameters"]["C"], "Seuil": v["hyperparameters"]["threshold"],
        "Micro-F1 val": v.get("metrics_val", {}).get("micro_f1"), "Micro-F1 test": v["metrics_test"]["micro_f1"],
        "Macro-F1 test": v["metrics_test"]["macro_f1"], "Tags / question": v["metrics_test"]["tags_per_post"],
        "Taille (Mo)": v["model_size_mb"],
        "Commit · date": f"{v.get('git_commit') or '?'} · {v['created_at'][8:10]}/{v['created_at'][5:7]}",
    } for v in versions])
    st.dataframe(reg, hide_index=True, width="stretch", column_config={
        "Micro-F1 val": st.column_config.NumberColumn(format="%.3f"),
        "Micro-F1 test": st.column_config.NumberColumn(format="%.3f"),
        "Macro-F1 test": st.column_config.NumberColumn(format="%.3f"),
        "Tags / question": st.column_config.NumberColumn(format="%.2f"),
    })
    with st.expander("Description des versions et règle de mise en production", icon=":material/rule:"):
        for v in versions:
            st.markdown(f"- **{v['version']}** — {v['description']}")
        st.markdown(
            "**Règle** : la production est choisie sur la **validation**, jamais sur le test (qui reste une mesure "
            "finale indépendante). Parmi les versions dont le seuil est recalé pour suggérer un nombre réaliste "
            "de tags, on retient le meilleur micro-F1 de validation. Un léger écart de classement sur le test "
            "(quelques millièmes) relève du bruit statistique sur 826 questions.")

    st.markdown("#### Quelle version retrouve le mieux les bons tags ?")
    df = comparison_rows(registry)
    n_test = prod["data"]["n_test"]
    st.markdown(f"Chaque modèle a suggéré des tags pour **{n_test} questions qu'il n'a jamais vues** pendant "
                "l'entraînement ; on compare ses suggestions aux vrais tags. **Plus la barre est longue, meilleur "
                "est le modèle.** Deux points de comparaison encadrent nos versions : une baseline naïve (toujours "
                "les 3 tags les plus fréquents) et BERT, un modèle de langue bien plus lourd (notebook 02).")
    metric = st.segmented_control("Score affiché", list(COMPARE), default="micro_f1",
                                  format_func=lambda m: COMPARE[m][0], key="cmp_metric") or "micro_f1"
    st.caption(COMPARE[metric][1])
    tab_chart, tab_table = st.tabs([":material/bar_chart: Graphique", ":material/table: Tableau"])
    with tab_chart:
        st.altair_chart(comparison_chart(df, metric), width="stretch")
    with tab_table:
        cols = {**{m: c[0] for m, c in COMPARE.items()}, "hamming_loss": "Taux d'erreur tag par tag ↓"}
        st.dataframe(df.set_index("Modèle")[list(cols)].rename(columns=cols).round(3), width="stretch")
    ours = df[df.kind != KINDS[2]][metric]
    refs = dict(zip(df["Modèle"], df[metric]))
    base_v, bert_v = refs.get("Baseline (3 tags les + fréquents)"), refs.get("BERT (non déployé)")
    msg = f"**À retenir** : nos 4 versions obtiennent entre {ours.min():.3f} et {ours.max():.3f}"
    if base_v is not None:
        msg += f", très au-dessus de la baseline ({base_v:.3f})"
    if bert_v is not None:
        msg += f", et au niveau de BERT ({bert_v:.3f})"
    msg += (". Les écarts entre versions sont faibles : la version en production n'est pas choisie sur ce "
            "graphique mais sur un jeu de validation séparé (voir la règle plus haut).")
    st.info(msg, icon=":material/lightbulb:")

    st.markdown("#### Détail par tag")
    c1, c2 = st.columns([1, 2])
    names = [v["version"] for v in versions]
    version = c1.selectbox("Version", names, index=names.index(registry["production"]),
                           format_func=lambda v: version_label(v, registry), key="per_tag_version")
    search = c2.text_input("Filtrer", placeholder="Rechercher un tag…", key="tag_search")
    per_tag = pd.DataFrame(fetch_version(version)["per_tag_test"]).sort_values("f1", ascending=False)
    st.caption(f"F1 par tag sur le jeu de test · {(per_tag.f1 < 0.3).sum()} tags sur {len(per_tag)} ont un F1 "
               "inférieur à 0,3 · support = nombre de questions de test portant ce tag.")
    if search:
        per_tag = per_tag[per_tag.tag.str.contains(search.strip().lower(), regex=False)]
    st.dataframe(
        per_tag.rename(columns={"tag": "Tag", "precision": "Précision", "recall": "Rappel", "f1": "F1",
                                "support": "Support"}),
        column_config={"F1": st.column_config.ProgressColumn(format="%.2f", min_value=0, max_value=1),
                       "Précision": st.column_config.NumberColumn(format="%.2f"),
                       "Rappel": st.column_config.NumberColumn(format="%.2f")},
        hide_index=True, width="stretch", height=360)
    st.caption(f"API : [{API_URL}/docs]({API_URL}/docs) · routes `GET /models` et `GET /models/{{version}}`")


# ---------- Application ----------

st.set_page_config(page_title="Tag Suggester", page_icon=":material/sell:", layout="wide")
st.markdown(CSS, unsafe_allow_html=True)
nav = st.navigation([
    st.Page(page_single, title="Suggérer", icon=":material/auto_awesome:", default=True, url_path="suggerer"),
    st.Page(page_csv, title="Fichier CSV", icon=":material/upload_file:", url_path="csv"),
    st.Page(page_models, title="Modèles", icon=":material/monitoring:", url_path="modeles"),
], position="top")
header(fetch_registry())
st.divider()
nav.run()
