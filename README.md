# Détection de Fausses Nouvelles — Système Multi-Agents

> **INF494 — Projet de Fin d'Études**
> Université Galatasaray, 2026
> **Étudiant :** Emre Özdemir &nbsp;·&nbsp; **Encadrant :** Uzay Çetin

Pipeline agentique pour vérifier l'authenticité d'un article de presse ou d'une
affirmation factuelle. Cinq agents spécialisés, orchestrés par LangGraph,
extraient les affirmations, recherchent des preuves en ligne et synthétisent un
rapport final en français.

---

## Architecture

```
URL / Affirmation
       │
       ▼
┌──────────────┐   ┌──────────────┐   ┌──────────────┐   ┌──────────────┐   ┌──────────────┐
│  Collecteur  │ → │  Extracteur  │ → │  Chercheur   │ → │  Analyste    │ → │  Rapporteur  │
│  (ingestion) │   │ (extraction  │   │ (recherche   │   │ (évaluation  │   │  (rapport    │
│              │   │ d'affirmat.) │   │ Tavily)      │   │ + pondération│   │   final)     │
│              │   │              │   │              │   │  des sources)│   │              │
└──────────────┘   └──────────────┘   └──────────────┘   └──────────────┘   └──────────────┘
```

| Agent       | Rôle                                                                | Technologie         |
|-------------|---------------------------------------------------------------------|---------------------|
| Collecteur  | Téléchargement et extraction du texte (article ou affirmation)      | newspaper3k + BS4   |
| Extracteur  | Identification des affirmations factuelles vérifiables              | Groq (Llama 3.3 70B)|
| Chercheur   | Recherche de sources externes pour chaque affirmation               | Tavily Search API   |
| Analyste    | Évaluation par claim (verdict + raisonnement + pondération sources) | Groq (Llama 3.3 70B)|
| Rapporteur  | Agrégation et génération du rapport Markdown final                  | Groq (Llama 3.3 70B)|

L'état partagé (`state.py`, `PipelineState`) circule entre les nœuds via
LangGraph (`graph.py`).

---

## Installation

```bash
# 1. Cloner le dépôt et créer un environnement virtuel
python3 -m venv venv
source venv/bin/activate

# 2. Installer les dépendances
pip install -r requirements.txt

# 3. Configurer les clés d'API dans .env
cat > .env <<EOF
GROQ_API_KEY=your_groq_key_here
TAVILY_API_KEY=your_tavily_key_here
EOF
```

---

## Utilisation

### Interface graphique (Streamlit)

```bash
streamlit run app.py
```

### Ligne de commande — pipeline unique

```python
from graph import run_pipeline

result = run_pipeline({
    "input_type": "url",
    "url": "https://apnews.com/article/...",
})
print(result["final_verdict"], result["final_confidence"])
print(result["final_report"])
```

### Évaluation sur un dataset

```bash
# Dataset manuel (data/test_articles.json)
python run_evaluation.py

# Dataset LIAR (échantillon de 100 affirmations)
python scripts/prepare_liar_sample.py
python run_evaluation.py --dataset liar

# Dataset custom (data/test_articles_custom.json)
python run_evaluation.py --dataset custom --limit 5
```

### Calcul des métriques

```bash
python metrics.py --dataset liar
```

Produit `data/results_<dataset>/_metrics.json` ainsi qu'un résumé lisible
(accuracy, precision, recall, F1, matrice de confusion, statistiques de coût
et de temps).

---

## Structure du projet

```
inf494-fake-news/
├── agents/                  # Implémentations des cinq agents
│   ├── collecteur.py
│   ├── extracteur.py
│   ├── chercheur.py
│   ├── analyste.py
│   ├── rapporteur.py
│   ├── groq_limiter.py      # Limiteur TPM/RPM/TPD pour Groq
│   └── utils.py             # Fonctions utilitaires partagées
├── data/                    # Datasets et résultats d'évaluation
│   ├── test_articles.json
│   ├── test_articles_liar.json
│   ├── test_articles_custom.json
│   ├── results/
│   ├── results_liar/
│   └── results_custom/
├── scripts/                 # Scripts utilitaires hors pipeline
│   └── prepare_liar_sample.py
├── tests/                   # Test runners manuels pour chaque agent
│   ├── test_collecteur.py
│   ├── test_extracteur.py
│   ├── test_chercheur.py
│   ├── test_analyste.py
│   ├── test_rapporteur.py
│   └── test_pipeline.py
├── app.py                   # Interface Streamlit
├── graph.py                 # Orchestration LangGraph
├── state.py                 # Schéma d'état partagé (TypedDict)
├── run_evaluation.py        # Évaluation batch sur un dataset
├── metrics.py               # Calcul des métriques
└── requirements.txt
```

---

## Tests

Chaque agent dispose d'un script de test manuel exécutable indépendamment :

```bash
python tests/test_collecteur.py
python tests/test_extracteur.py
python tests/test_chercheur.py
python tests/test_analyste.py
python tests/test_rapporteur.py
python tests/test_pipeline.py     # bout-en-bout
```

Les scripts appellent les vrais services (Groq, Tavily), donc les clés d'API
doivent être configurées.

---

## Pondération des sources

L'agent Analyste classifie chaque source d'évidence selon une hiérarchie
explicite (`agents/analyste.py`) :

1. **fact_checker** — Snopes, PolitiFact, AFP Factuel, Reuters, AP (autorité)
2. **mainstream** — BBC, NYT, Le Monde, etc. (fiabilité élevée)
3. **academic_gov** — `.gov`, `.edu`, NIH, OMS, Wikipedia
4. **social_media** — Facebook, Instagram, X, TikTok (faible fiabilité)
5. **other** — jugement au cas par cas

Cette pondération est inscrite dans le prompt système : un fact-checker qui
contredit une affirmation l'emporte sur dix posts de réseaux sociaux qui la
soutiennent.

---

## Limites connues

- Le pipeline dépend de quotas externes (Groq free-tier, Tavily). Le limiteur
  Groq évite les 429 mais ralentit la cadence sur de gros datasets.
- La détection de langue (`detect_language_simple`) est volontairement simple
  (mots-clés) ; suffisante pour fr/en/tr.
- Les paywalls et pages JS-rendered ne sont pas franchies par le Collecteur.
- L'évaluation est exécutée hors-ligne ; la véracité d'une affirmation peut
  évoluer avec le temps (nouvelles sources publiées après l'évaluation).
