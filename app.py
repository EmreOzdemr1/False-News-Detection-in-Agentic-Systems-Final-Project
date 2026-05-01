"""
Streamlit UI for the fake news detection pipeline.
Run with: streamlit run app.py
"""
import streamlit as st
from graph import run_pipeline


VERDICT_EMOJI = {
    "vrai": "✅",
    "probablement_vrai": "🟢",
    "incertain": "⚪",
    "probablement_faux": "🟡",
    "faux": "❌",
}

VERDICT_COLOR = {
    "vrai": "#16a34a",
    "probablement_vrai": "#65a30d",
    "incertain": "#6b7280",
    "probablement_faux": "#ea580c",
    "faux": "#dc2626",
}


st.set_page_config(
    page_title="Détection de Fausses Nouvelles",
    page_icon="🔍",
    layout="wide",
)

st.title("🔍 Détection de Fausses Nouvelles")
st.caption("Système agentique multi-agents — INF494 Projet de Fin d'Études")

# Sidebar info
with st.sidebar:
    st.header("À propos")
    st.markdown("""
    Ce système utilise **5 agents spécialisés** pour vérifier l'authenticité
    d'un article ou d'une affirmation:

    1. **Collecteur** — Ingère l'article
    2. **Extracteur** — Extrait les affirmations
    3. **Chercheur** — Recherche des preuves (Tavily)
    4. **Analyste** — Évalue la véracité
    5. **Rapporteur** — Génère le rapport final

    **Modèle:** Llama 3.3 70B (Groq)
    **Recherche:** Tavily Search API
    **Orchestration:** LangGraph
    """)

    st.divider()
    st.markdown("**Étudiant:** Emre Özdemir")
    st.markdown("**Encadrant:** Uzay Çetin")

# Main input
input_mode = st.radio(
    "Mode d'entrée",
    ["URL d'article", "Affirmation directe"],
    horizontal=True,
)

if input_mode == "URL d'article":
    url = st.text_input(
        "URL de l'article à vérifier",
        placeholder="https://www.bbc.com/news/...",
    )
    submit = st.button("🚀 Analyser l'article", type="primary", disabled=not url)
    input_data = {"input_type": "url", "url": url} if url else None
else:
    claim = st.text_area(
        "Affirmation à vérifier",
        placeholder="Ex: Mel Gibson a exposé un culte au Congrès en avril 2026.",
        height=100,
    )
    submit = st.button("🚀 Vérifier l'affirmation", type="primary", disabled=not claim)
    input_data = {"input_type": "claim_text", "claim_text": claim} if claim else None


if submit and input_data:
    progress = st.progress(0, text="Démarrage du pipeline...")
    status = st.empty()

    try:
        progress.progress(10, text="🔍 Le pipeline analyse votre contenu...")
        status.info("Cela peut prendre 30 secondes à 1 minute selon le nombre d'affirmations à vérifier.")

        result = run_pipeline(input_data)

        progress.progress(100, text="✅ Analyse terminée!")
        status.empty()

        # ==================== VERDICT GLOBAL ====================
        verdict = result.get("final_verdict", "incertain")
        confidence = result.get("final_confidence", 0.0)
        emoji = VERDICT_EMOJI.get(verdict, "⚪")
        color = VERDICT_COLOR.get(verdict, "#6b7280")

        st.markdown("---")
        col1, col2, col3 = st.columns([1, 2, 1])
        with col2:
            st.markdown(
                f"<div style='text-align:center; padding:20px; border-radius:10px; "
                f"background-color:{color}20; border:2px solid {color}'>"
                f"<div style='font-size:60px'>{emoji}</div>"
                f"<div style='font-size:32px; color:{color}; font-weight:bold'>"
                f"{verdict.replace('_', ' ').upper()}</div>"
                f"<div style='font-size:18px; color:#6b7280'>"
                f"Confiance: {confidence:.0%}</div></div>",
                unsafe_allow_html=True,
            )

        st.markdown("---")

        # ==================== METADATA ====================
        metadata = result.get("metadata", {})
        if metadata.get("title"):
            st.subheader("📰 Article analysé")
            mcol1, mcol2 = st.columns(2)
            with mcol1:
                st.markdown(f"**Titre:** {metadata.get('title', 'N/A')}")
                st.markdown(f"**Source:** {metadata.get('source_domain', 'N/A')}")
            with mcol2:
                st.markdown(f"**Langue:** {metadata.get('language', 'N/A')}")
                if metadata.get('publish_date'):
                    st.markdown(f"**Date:** {metadata.get('publish_date')}")

        # ==================== FINAL REPORT ====================
        st.subheader("📋 Rapport détaillé")
        st.markdown(result.get("final_report", "(pas de rapport)"))

        # ==================== PER-CLAIM VERDICTS ====================
        verdicts = result.get("verdicts", [])
        if verdicts:
            st.subheader(f"🔬 Détail des affirmations ({len(verdicts)})")
            for v in verdicts:
                ve = VERDICT_EMOJI.get(v["verdict"], "⚪")
                with st.expander(f"{ve} **Affirmation {v['claim_id']}** — {v['verdict']} ({v['confidence']:.0%})"):
                    st.markdown(f"**Affirmation:** {v['claim_text']}")
                    st.markdown(f"**Raisonnement:** {v['reasoning']}")
                    if v.get("sources_used"):
                        st.markdown(f"**Sources utilisées ({len(v['sources_used'])}):**")
                        for src in v["sources_used"][:5]:
                            st.markdown(f"- {src}")

        # ==================== TIMINGS ====================
        timings = result.get("timings", {})
        if timings:
            with st.expander("⏱️ Temps d'exécution par agent"):
                tcol1, tcol2 = st.columns(2)
                with tcol1:
                    st.markdown(f"- **Collecteur:** {timings.get('collecteur', 0):.1f}s")
                    st.markdown(f"- **Extracteur:** {timings.get('extracteur', 0):.1f}s")
                    st.markdown(f"- **Chercheur:** {timings.get('chercheur', 0):.1f}s")
                with tcol2:
                    st.markdown(f"- **Analyste:** {timings.get('analyste', 0):.1f}s")
                    st.markdown(f"- **Rapporteur:** {timings.get('rapporteur', 0):.1f}s")
                    st.markdown(f"- **TOTAL:** {timings.get('total', 0):.1f}s")

        # ==================== ERRORS ====================
        errors = result.get("errors", [])
        if errors:
            with st.expander(f"⚠️ Erreurs rencontrées ({len(errors)})"):
                for err in errors:
                    st.warning(err)

    except Exception as e:
        progress.empty()
        status.error(f"❌ Erreur: {e}")
        st.exception(e)


# Footer
st.markdown("---")
st.caption("INF494 — Université Galatasaray — 2026")