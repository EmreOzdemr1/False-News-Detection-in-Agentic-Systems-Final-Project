"""
Shared state for the multi-agent fake news detection pipeline.

Every agent reads from and writes to this state. LangGraph passes it
between nodes automatically.
"""
from typing import TypedDict, List, Dict, Optional, Literal
from typing_extensions import NotRequired


class Claim(TypedDict):
    """A single verifiable factual claim extracted from an article."""
    id: int
    text: str
    language: str  # "en", "fr", "tr", etc.


class Evidence(TypedDict):
    """A single piece of evidence found by the Chercheur agent."""
    claim_id: int
    source_url: str
    source_title: str
    source_domain: str
    snippet: str
    relevance_score: float  # 0.0 - 1.0, from Tavily


class Verdict(TypedDict):
    """Verdict for a single claim, produced by the Analyste."""
    claim_id: int
    claim_text: str
    verdict: Literal[
        "vrai",
        "probablement_vrai",
        "incertain",
        "probablement_faux",
        "faux"
    ]
    confidence: float  # 0.0 - 1.0
    reasoning: str
    sources_used: List[str]  # URLs


class Metadata(TypedDict):
    """Article metadata extracted by Collecteur."""
    title: str
    authors: List[str]
    publish_date: Optional[str]
    source_domain: str
    language: str


class PipelineState(TypedDict):
    """
    The full state passed between agents in the LangGraph.
    NotRequired fields are populated as the pipeline progresses.
    """
    # Input (always present)
    input_type: Literal["url", "claim_text"]
    url: NotRequired[str]
    claim_text: NotRequired[str]

    # Filled by Collecteur
    article_text: NotRequired[str]
    metadata: NotRequired[Metadata]

    # Filled by Extracteur
    claims: NotRequired[List[Claim]]

    # Filled by Chercheur
    evidence: NotRequired[List[Evidence]]

    # Filled by Analyste
    verdicts: NotRequired[List[Verdict]]

    # Filled by Rapporteur
    final_verdict: NotRequired[str]
    final_confidence: NotRequired[float]
    final_report: NotRequired[str]

    # Bookkeeping
    errors: NotRequired[List[str]]
    timings: NotRequired[Dict[str, float]]  # agent_name -> seconds