"""Sub-question generation and de-duplication."""

from typing import List, Optional

from src.llm import LLMClient, chat, parse_json_from_llm


def format_cluster_context(cluster: dict, max_tables: Optional[int] = None) -> str:
    """Human-readable cluster blurb for prompts. If max_tables is provided, only include the first max_tables tables."""
    desc = cluster.get("description", "")
    lines = [f"Topics/descriptions: {desc}", "Tables:"]
    for t in cluster.get("tables", [])[:max_tables]:
        cols = ", ".join((t.get("columns") or [])[:8])
        title = t.get("title", "")
        lines.append(
            f"- {t.get('table_id')}: {title}. Columns: {cols}. "
            f"Description: {t.get('description')[:200]}"
        )
    if max_tables:
        extra = len(cluster.get("tables", [])) - max_tables
        if extra > 0:
            lines.append(f"... and {extra} more tables")
    return "\n".join(lines)


def generate_subquestions(
    llm: LLMClient,
    user_query: str,
    cluster: dict,
    k: int,
    temperature: float,
) -> List[str]:
    """Ask LLM for diverse sub-questions answerable from this cluster."""
    prompt = f"""Your task is to decompose the provided research question into smaller analytical sub-questions that can each be answered using the available tables using data retrieved from a simple or advanced SQL query. Make sure the sub-questions are phrased to be standalone –– the wording should contain all the relevant information needed to answer it, not being dependent on other sub-questions or the original research question or the list of available table names.

RESEARCH QUESTION:
{user_query}

AVAILABLE TABLES:
{format_cluster_context(cluster)}

Return ONLY valid JSON:
{{"subquestions": ["...", "...", ...]}}

Requirements:
- Provide up to {k} diverse sub-questions relevant to the research question and the available tables.
- If none of the available tables are relevant to the research question, return an empty list.
- Each sub-question must be one short sentence.
- Each must be answerable using ONLY the available tables.
- Cover different analysis angles (counts, comparisons, trends, distributions).
- Do not repeat the full research question verbatim."""

    raw = chat(llm, prompt, temperature=temperature)
    data = parse_json_from_llm(raw)
    items = data.get("subquestions") or data.get("questions") or []
    out = [str(q).strip() for q in items if str(q).strip()]
    if len(out) < k:
        print(f"[WARNING] Generated {len(out)} sub-questions, but {k} were requested.")
    return out[:k]


def filter_semantically_duplicate_subquestions(
    llm: LLMClient,
    answered: List[str],
    candidates: List[str],
    temperature: float,
) -> List[str]:
    """
    One LLM call: remove candidates equivalent to already-answered sub-questions.
    Returns the filtered candidate list.
    """
    if not answered or not candidates:
        return candidates

    numbered = "\n".join(f"{i+1}. {c}" for i, c in enumerate(candidates))
    answered_block = "\n".join(f"- {a}" for a in answered)

    prompt = f"""Your task is to remove questions from the "Candidate questions" list that are duplicate in meaning to one of the questions in the "Already answered" list.

Already answered:
{answered_block}

Candidate questions:
{numbered}

Return ONLY valid JSON:
{{"remove_indices": [1, 3]}}

List only the indices of candidate questions that need to be removed. Make sure to look for semantic equivalence to an already-answered question (same intent, not just similar wording). Return an empty list if none should be removed."""

    raw = chat(llm, prompt, temperature=temperature)
    data = parse_json_from_llm(raw)
    remove = set(int(i) for i in (data.get("remove_indices") or []))

    kept = []
    for i, c in enumerate(candidates, start=1):
        if i not in remove:
            kept.append(c)
    return kept
