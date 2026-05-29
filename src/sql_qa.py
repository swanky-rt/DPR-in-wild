"""Generate SQL and natural-language answers from query results."""

from typing import List, Optional

from src.llm import LLMClient, chat
from src.sql_db import extract_sql_from_llm


def generate_sql(
    llm: LLMClient,
    sub_question: str,
    schema_string: str,
    samples_string: str,
    temperature: float,
    max_tokens: int = 4096,
) -> str:
    system_prompt = """You are a SQLite expert."""
    prompt = f"""You are given a question and a schema. Your task is to write ONE SELECT query that answers the provided question using ONLY the tables and columns from the provided schema.

Schema:
{schema_string}

Example rows:
{samples_string}

Question: {sub_question}

Rules:
- Use only tables/columns from the provided schema.
- Output ONLY the SQL statement (no markdown, no other text).
- You may use aggregates (COUNT, GROUP BY, MIN, MAX, SUM, AVG, etc.), for instance, when the question asks for patterns, distributions, counts, rankings, comparisons, or ranges.
- When appropriate, you may use advanced SQL features (joins, subqueries, window functions, etc.).
- Make sure you sort the results by the most relevant column(s) when appropriate so that the results are easy to understand.
- Never invent tables or columns that are not present in the provided schema."""

    raw = chat(llm, prompt, system_prompt=system_prompt, temperature=temperature, max_tokens=max_tokens)
    return extract_sql_from_llm(raw)


def refine_sql_with_error(
    llm: LLMClient,
    sub_question: str,
    schema_string: str,
    samples_string: str,
    previous_sql: str,
    error_message: Optional[str],
    empty_result: bool,
    temperature: float,
    max_tokens: int = 4096,
    attempts_log: Optional[List[dict]] = None,
) -> str:
    """
    SQL refinement step (Stage-3-style): debug observed errors or empty results
    and return a corrected query.
    """
    attempts_text = ""
    if attempts_log:
        last = attempts_log[-3:]
        attempts_text = "\n".join(
            f"- attempt {a.get('attempt')}: ok={a.get('ok')} row_count={a.get('row_count')} error={a.get('error')}"
            for a in last
        )

    system_prompt = "You are a SQLite debugging assistant."
    prompt = f"""You previously wrote a SQL query for a question, but it failed or returned 0 rows. Your task is to refine the query to fix the issue.

Schema:
{schema_string}

Example rows:
{samples_string}

Question:
{sub_question}

Previous SQL:
{previous_sql}

Observed issue:
- error_message: {error_message or "(none)"}
- empty_result (0 rows): {empty_result}

Recent attempts:
{attempts_text or "(none)"}

Rules:
- Use only tables/columns from the provided schema.
- Output ONLY the SQL statement (no markdown, no other text).
- You may use aggregates (COUNT, GROUP BY, MIN, MAX, SUM, AVG, etc.), for instance, when the question asks for patterns, distributions, counts, rankings, comparisons, or ranges.
- When appropriate, you may use advanced SQL features (joins, subqueries, window functions, etc.).
- Make sure you sort the results by the most relevant column(s) when appropriate so that the results are easy to understand.
- Never invent tables or columns that are not present in the provided schema.
- If the previous SQL returned an empty result, simplify the query.
- Prefer single-table unless there is a clear join key shared by tables.
"""
    raw = chat(
        llm,
        prompt,
        system_prompt=system_prompt,
        temperature=temperature,
        max_tokens=max_tokens,
    )
    return extract_sql_from_llm(raw)


def answer_from_sql_results(
    llm: LLMClient,
    sub_question: str,
    sql: str,
    execution_result: dict,
    temperature: float,
    max_rows: Optional[int] = 100,
    max_tokens: int = 4096,
) -> str:
    """Turn SQL output into a short grounded answer."""
    if not execution_result.get("ok"):
        return f"Could not answer: {execution_result.get('error')}"

    rows = execution_result.get("rows") or []
    preview = str(rows[:max_rows])

    prompt = f"""Answer the question using ONLY the SQL results below. Be concise (2-5 sentences). Mention key numbers. If results are empty, say so.

Question: {sub_question}

SQL Query:
{sql}

Results ({execution_result.get('row_count', 0)} rows{", showing up to " + str(max_rows) if max_rows else ""}):
{preview}
"""
    return chat(llm, prompt, temperature=temperature, max_tokens=max_tokens)
