from langgraph.graph import StateGraph, START, END

from app.agent.state import AgentState
from app.agent.nodes import (
    retrieve_node,
    grade_node,
    answer_node
)


# Decide what happens after grading
def decide_after_grading(state: AgentState) -> str:

    # If relevant chunks exist, generate an answer
    if state["relevant_chunks"]:
        return "answer"

    # If a rewritten question is ready, retrieve again
    if state["retry_pending"]:
        return "retry"

    # If no relevant chunks remain, stop
    return "not_found"


# Create the graph
graph_builder = StateGraph(AgentState)


# Register the three main nodes
graph_builder.add_node("retrieve", retrieve_node)
graph_builder.add_node("grade", grade_node)
graph_builder.add_node("answer", answer_node)


# Connect the starting point
graph_builder.add_edge(START, "retrieve")

# Connect retrieval to grading
graph_builder.add_edge("retrieve", "grade")


# Conditional routing after grading
graph_builder.add_conditional_edges(
    "grade",
    decide_after_grading,
    {
        "answer": "answer",
        "retry": "retrieve",
        "not_found": END
    }
)


# End after answer generation
graph_builder.add_edge("answer", END)


# Compile the graph
brand_qa_graph = graph_builder.compile()