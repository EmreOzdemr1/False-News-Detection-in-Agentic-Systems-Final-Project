"""
LangGraph orchestration: connects all 5 agents into a sequential pipeline.

Flow:
    START → Collecteur → Extracteur → Chercheur → Analyste → Rapporteur → END

Each node receives the shared PipelineState, performs its work, and returns
an updated state. LangGraph handles the routing.
"""
import time
from langgraph.graph import StateGraph, START, END

from state import PipelineState
from agents.collecteur import collecteur
from agents.extracteur import extracteur
from agents.chercheur import chercheur
from agents.analyste import analyste
from agents.rapporteur import rapporteur


def build_graph():
    """Build and compile the LangGraph pipeline."""
    workflow = StateGraph(PipelineState)

    # Add nodes
    workflow.add_node("collecteur", collecteur)
    workflow.add_node("extracteur", extracteur)
    workflow.add_node("chercheur", chercheur)
    workflow.add_node("analyste", analyste)
    workflow.add_node("rapporteur", rapporteur)

    # Linear flow
    workflow.add_edge(START, "collecteur")
    workflow.add_edge("collecteur", "extracteur")
    workflow.add_edge("extracteur", "chercheur")
    workflow.add_edge("chercheur", "analyste")
    workflow.add_edge("analyste", "rapporteur")
    workflow.add_edge("rapporteur", END)

    return workflow.compile()


def run_pipeline(input_data: dict) -> dict:
    """
    Run the full pipeline on a single input.

    input_data must contain either:
      - {"input_type": "url", "url": "..."}
      - {"input_type": "claim_text", "claim_text": "..."}
    """
    graph = build_graph()
    initial_state: PipelineState = {
        **input_data,
        "errors": [],
        "timings": {},
    }

    start = time.time()
    final_state = graph.invoke(initial_state)
    final_state["timings"]["total"] = time.time() - start

    return dict(final_state)