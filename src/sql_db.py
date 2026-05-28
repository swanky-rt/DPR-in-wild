"""SQLite helpers: load lake tables and run SQL for a cluster."""

import json
import os
import re
import sqlite3
from typing import Any, Dict, List, Set, Tuple

from src.utils import load_json


def load_table_from_lake(tables_lake_dir: str, table_id: str) -> dict:
    path = os.path.join(tables_lake_dir, f"{table_id}.json")
    if not os.path.isfile(path):
        raise FileNotFoundError(f"Table JSON not found: {path}")
    return load_json(path)


def load_cluster_table_metas(tables_lake_dir: str, table_ids: List[str]) -> Dict[str, dict]:
    metas = {}
    for tid in table_ids:
        metas[tid] = load_table_from_lake(tables_lake_dir, tid)
    return metas


def _sql_safe_identifier(name: str) -> str:
    s = re.sub(r"[^0-9a-zA-Z_]", "_", str(name or "").strip())
    if not s:
        s = "col"
    if s[0].isdigit():
        s = f"col_{s}"
    return s


def _sql_quote_identifier(name: str) -> str:
    return '"' + str(name).replace('"', '""') + '"'


def _to_sqlite_scalar(v: Any) -> Any:
    if v is None:
        return None
    if isinstance(v, (str, int, float)):
        return v
    if isinstance(v, dict) and "value" in v:
        return v.get("value")
    if isinstance(v, list) and v:
        first = v[0]
        if isinstance(first, (str, int, float)) or first is None:
            return first
    return str(v)


def build_cluster_sqlite(table_metas: Dict[str, dict]) -> Tuple[sqlite3.Connection, str]:
    """
    In-memory SQLite DB with one table per table_id (T1, T2, ...).
    Returns (connection, schema_string for LLM prompts).
    """
    conn = sqlite3.connect(":memory:")
    cursor = conn.cursor()
    schema_lines = []

    for table_id, meta in table_metas.items():
        cols = meta.get("columns") or []
        used: Set[str] = set()
        col_map = {}
        col_defs = []
        schema_cols = []

        for c in cols:
            col_name = str(c)
            safe = _sql_safe_identifier(col_name)
            if safe in used:
                k = 2
                while f"{_sql_safe_identifier(col_name)}_{k}" in used:
                    k += 1
                safe = f"{_sql_safe_identifier(col_name)}_{k}"
            used.add(safe)
            col_map[col_name] = safe
            col_defs.append(f"{_sql_quote_identifier(safe)} TEXT")
            schema_cols.append(f"{safe} (TEXT)")

        if not col_defs:
            col_defs = ["col TEXT"]
            schema_cols = ["col (TEXT)"]

        table_sql = _sql_quote_identifier(str(table_id))
        cursor.execute(f"DROP TABLE IF EXISTS {table_sql}")
        cursor.execute(f"CREATE TABLE {table_sql} ({', '.join(col_defs)})")
        schema_lines.append(f"Table: {table_id}, Columns: {', '.join(schema_cols)}")

        rows_meta = meta.get("rows") or []
        logical_rows: List[Dict[str, Any]] = []

        if rows_meta:
            sample = rows_meta[0]
            if isinstance(sample, dict) and any(k in sample for k in cols):
                for r in rows_meta:
                    if isinstance(r, dict):
                        logical_rows.append({str(c): r.get(str(c)) for c in cols})
            elif isinstance(sample, dict) and "value" in sample and cols:
                step = len(cols)
                for i in range(0, len(rows_meta), step):
                    chunk = rows_meta[i : i + step]
                    if len(chunk) != step:
                        break
                    row_obj = {}
                    for col_name, cell in zip(cols, chunk):
                        row_obj[str(col_name)] = (
                            cell.get("value") if isinstance(cell, dict) else cell
                        )
                    logical_rows.append(row_obj)

        if logical_rows:
            safe_cols = [col_map[str(c)] for c in cols]
            placeholders = ", ".join(["?"] * len(safe_cols))
            col_list_sql = ", ".join(_sql_quote_identifier(c) for c in safe_cols)
            insert_sql = (
                f"INSERT INTO {table_sql} ({col_list_sql}) VALUES ({placeholders})"
            )
            batch = [
                [_to_sqlite_scalar(r.get(str(c))) for c in cols] for r in logical_rows
            ]
            cursor.executemany(insert_sql, batch)

    conn.commit()
    return conn, "\n".join(schema_lines)


def fetch_sample_rows(conn: sqlite3.Connection, table_ids: List[str], limit: int = 3) -> str:
    """Example rows for SQL generation prompts."""
    lines = []
    cur = conn.cursor()
    for tid in table_ids:
        try:
            cur.execute(f'SELECT * FROM "{tid}" LIMIT {limit}')
            rows = cur.fetchall()
            colnames = [d[0] for d in cur.description] if cur.description else []
            lines.append(f"Table {tid} samples: {colnames} -> {rows[:limit]}")
        except Exception as e:
            lines.append(f"Table {tid}: (could not sample: {e})")
    return "\n".join(lines)


def execute_sql(conn: sqlite3.Connection, sql: str, row_limit: int = 50) -> Dict[str, Any]:
    """Run SQL and return status + preview rows."""
    sql = (sql or "").strip().rstrip(";")
    if not sql.upper().startswith("SELECT"):
        return {"ok": False, "error": "Only SELECT queries are allowed." + sql, "rows": []}

    # Safety: append LIMIT if missing
    if "LIMIT" not in sql.upper():
        sql = f"{sql} LIMIT {row_limit}"

    cur = conn.cursor()
    try:
        cur.execute(sql)
        rows = cur.fetchall()
        cols = [d[0] for d in cur.description] if cur.description else []
        preview = [dict(zip(cols, row)) for row in rows[:row_limit]]
        return {"ok": True, "error": None, "row_count": len(rows), "rows": preview}
    except Exception as e:
        return {"ok": False, "error": str(e), "rows": []}


def extract_sql_from_llm(raw: str) -> str:
    text = (raw or "").strip()
    text = re.sub(r"^```\w*\n?", "", text)
    text = re.sub(r"\n?```\s*$", "", text)
    m = re.search(r"(SELECT[\s\S]+)", text, re.IGNORECASE)
    return (m.group(1) if m else text).strip().rstrip(";")
