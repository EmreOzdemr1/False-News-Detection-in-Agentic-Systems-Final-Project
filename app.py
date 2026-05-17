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


def _configure_page() -> None:
    st.set_page_config(
        page_title="Détection de Fausses Nouvelles",
        page_icon="🔍",
        layout="wide",
    )
    st.title("🔍 Détection de Fausses Nouvelles")
    st.caption("Système agentique multi-agents — INF494 Projet de Fin d'Études")


def _render_sidebar() -> None:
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


def _collect_input() -> tuple[dict | None, bool]:
    """Render the input form and return (input_data, submit_clicked)."""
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

    return input_data, submit


def _render_verdict(verdict: str, confidence: float) -> None:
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


def _render_metadata(metadata: dict) -> None:
    if not metadata.get("title"):
        return
    st.subheader("📰 Article analysé")
    mcol1, mcol2 = st.columns(2)
    with mcol1:
        st.markdown(f"**Titre:** {metadata.get('title', 'N/A')}")
        st.markdown(f"**Source:** {metadata.get('source_domain', 'N/A')}")
    with mcol2:
        st.markdown(f"**Langue:** {metadata.get('language', 'N/A')}")
        if metadata.get('publish_date'):
            st.markdown(f"**Date:** {metadata.get('publish_date')}")


def _render_per_claim_verdicts(verdicts: list) -> None:
    if not verdicts:
        return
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


def _render_timings(timings: dict) -> None:
    if not timings:
        return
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


def _render_errors(errors: list) -> None:
    if not errors:
        return
    with st.expander(f"⚠️ Erreurs rencontrées ({len(errors)})"):
        for err in errors:
            st.warning(err)


def _render_results(result: dict) -> None:
    verdict = result.get("final_verdict", "incertain")
    confidence = result.get("final_confidence", 0.0)

    _render_verdict(verdict, confidence)
    _render_metadata(result.get("metadata", {}))

    st.subheader("📋 Rapport détaillé")
    st.markdown(result.get("final_report", "(pas de rapport)"))

    _render_per_claim_verdicts(result.get("verdicts", []))
    _render_timings(result.get("timings", {}))
    _render_errors(result.get("errors", []))


def main() -> None:
    _configure_page()
    _render_sidebar()
    input_data, submit = _collect_input()

    if submit and input_data:
        progress = st.progress(0, text="Démarrage du pipeline...")
        status = st.empty()
        try:
            progress.progress(10, text="🔍 Le pipeline analyse votre contenu...")
            status.info("Cela peut prendre 30 secondes à 1 minute selon le nombre d'affirmations à vérifier.")

            result = run_pipeline(input_data)

            progress.progress(100, text="✅ Analyse terminée!")
            status.empty()

            _render_results(result)
        except Exception as e:
            progress.empty()
            status.error(f"❌ Erreur: {e}")
            st.exception(e)

    st.markdown("---")
    st.caption("INF494 — Université Galatasaray — 2026")


main()
