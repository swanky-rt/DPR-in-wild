"""Select which inference cluster to explore next."""

import random
from typing import Dict, List, Optional


def select_cluster(
    candidate_clusters: List[dict],
    method: str,
    rng: random.Random,
    state: Optional[Dict] = None,
) -> dict:
    """
    Pick one cluster from candidates.

    state tracks visit counts for future bandit methods.
    """
    if not candidate_clusters:
        raise ValueError("No candidate clusters to select from.")

    if method == "random":
        return rng.choice(candidate_clusters)

    if method == "ucb":
        # TODO: implement UCB using relevance scores stored in state
        raise NotImplementedError("UCB is not implemented yet.")

    if method == "epsilon-greedy":
        # TODO: implement epsilon-greedy using state["cluster_scores"]
        raise NotImplementedError("Epsilon-greedy is not implemented yet.")
    
    if method == "llm":
        # TODO: implement LLM-based cluster selection
        raise NotImplementedError("LLM-based cluster selection is not implemented yet.")

    raise ValueError(f"Unknown cluster_selection_method: {method}")
