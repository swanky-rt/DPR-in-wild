"""LLM prior elicitation for cluster bandit selection (AutoDiscovery boolean_cat style)."""

from __future__ import annotations

from typing import Dict, Tuple

from src.cluster_selection import bandit_quality_label
from src.llm import LLMClient, chat_many, parse_json_dict_from_llm
from src.subquestions import format_cluster_context
from src.utils import log

JEFFREYS_ALPHA = 0.5
JEFFREYS_BETA = 0.5

_SCORE_PER_CATEGORY = {
    "definitely_false": 0.0,
    "maybe_false": 0.25,
    "uncertain": 0.5,
    "maybe_true": 0.75,
    "definitely_true": 1.0,
}

_BELIEF_TO_COUNT_KEY = {
    "definitely true": "definitely_true",
    "maybe true": "maybe_true",
    "uncertain": "uncertain",
    "maybe false": "maybe_false",
    "definitely false": "definitely_false",
}

_COUNT_KEYS = tuple(_SCORE_PER_CATEGORY.keys())


def _empty_counts() -> Dict[str, int]:
    return {key: 0 for key in _COUNT_KEYS}


def parse_belief_label(raw: str) -> str | None:
    """Parse one LLM belief sample; None if invalid or cannot comment."""
    try:
        data = parse_json_dict_from_llm(raw)
        belief = str(data.get("belief", "")).strip().lower()
    except ValueError:
        return None
    if belief == "cannot comment":
        return None
    return belief if belief in _BELIEF_TO_COUNT_KEY else None


def categorical_counts_to_beta_params(counts: Dict[str, int]) -> Tuple[float, float]:
    """Map categorical counts to Beta(alpha, beta) with Jeffreys prior."""
    frac_alpha = sum(
        counts[key] * score for key, score in _SCORE_PER_CATEGORY.items()
    )
    n_valid = sum(counts.values())
    frac_beta = n_valid - frac_alpha
    return JEFFREYS_ALPHA + frac_alpha, JEFFREYS_BETA + frac_beta


def elicit_cluster_prior(
    llm: LLMClient,
    *,
    user_query: str,
    cluster: dict,
    bandit_reward: str,
    n_samples: int,
    temperature: float,
    silent: bool = False,
) -> Tuple[float, float, Dict[str, int]]:
    """Sample LLM beliefs n times; return Beta prior parameters and raw counts."""
    quality_label = bandit_quality_label(bandit_reward)
    cluster_id = cluster.get("cluster_id") or "unknown"
    prompt = f"""You are a research scientist assessing whether the given cluster of tables and passages will be useful to answer the following research question.

RESEARCH QUESTION:
{user_query}

CLUSTER OF TABLES AND PASSAGES (id={cluster_id}):
{format_cluster_context(cluster, max_tables=50)}

Will this cluster be helpful to answer the research question, primarily when assessing the {quality_label}?

Return ONLY valid JSON:
{{"belief": "<one of: definitely true, maybe true, uncertain, maybe false, definitely false, cannot comment>"}}"""

    system_prompt = (
        "You are a research scientist skilled at analyzing scientific hypotheses. "
        "Use your prior knowledge of the research domain to assess the cluster."
    )
    raws = chat_many(
        llm,
        prompt,
        n=n_samples,
        system_prompt=system_prompt,
        temperature=temperature,
        feature="cluster_prior",
        json_mode=True,
    )
    counts = _empty_counts()
    for raw in raws:
        belief = parse_belief_label(raw)
        if belief is None:
            continue
        count_key = _BELIEF_TO_COUNT_KEY[belief]
        counts[count_key] += 1

    if sum(counts.values()) == 0:
        log(
            f"No valid LLM prior samples for cluster {cluster_id}; "
            "using Jeffreys prior.",
            silent=silent,
        )
        return JEFFREYS_ALPHA, JEFFREYS_BETA, counts

    alpha, beta = categorical_counts_to_beta_params(counts)
    return alpha, beta, counts
