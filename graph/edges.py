"""
Edge routing functions for the Build Planner Agent graph.
"""

from graph.state import PlannerState


def route_after_architecture(state: PlannerState) -> str:
    """
    Route after the human architecture review.

    If an architecture was chosen (review_status == "approved"), proceed to Phase 2.
    If the review was rejected or cancelled, end the graph.
    """
    review_status = state.get("review_status", "pending")

    if review_status == "approved":
        return "data_agent"

    # Review rejected or no decision — surface the issue
    print(f"[Router] Architecture review status: {review_status} — ending graph")
    return "end"


def route_post_parallel(state: PlannerState) -> str:
    """
    After parallel data + risk agents complete, route to delivery.
    Currently a simple passthrough — kept for future fan-in logic.
    """
    return "delivery_agent"
